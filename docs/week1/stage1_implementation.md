# Stage 1 逐层蒸馏：实现说明（结合代码）

本文按当前仓库代码逐段说明 stage1 到底做了什么，并在最后给出 “loss 到 layer=2 仍爆炸” 的代码级排查清单。

---

## 0. 先回答两个问题

### 0.1 W_block 现在是 teacher − student 吗？

**是。** 当前 `fit_block_projection` 的默认路径是闭式闭环（closed-loop），拟合目标是：

```python
# bottleneck_moe/compression.py:423-427
teacher_next = teacher_outputs.hidden_states[layer_idx + 1]
if closed_loop:
    target = teacher_next - hidden_states          # 教师下一层 − 学生当前层输入
else:
    target = teacher_next - teacher_outputs.hidden_states[layer_idx]
```

其中：
- `hidden_states` 来自 `student.model(..., stop_layer=layer_idx)`（`compression.py:395-400`），即**学生自己前 l 层真实跑出来的** \(X_l^{S}\)，不是教师 hidden；
- `teacher_next` 来自教师用**原始 input_ids** 完整前向后的 `hidden_states[l+1]`，即 \(X_{l+1}^{T}\)；
- stage1 调用时显式传参（`scripts/train_stage1.py:133-143`）：

```python
fit_block_projection(
    student, teacher, dataloader, layer_idx, device,
    ridge=args.ridge,
    max_batches=args.fit_block_batches,
    closed_loop=True,
    use_moe=use_moe,
    distributed=is_distributed(),
)
```

对比旧实现（`git show e91471a`）：旧 `closed_loop` 分支是把**学生的 hidden** 塞进 `teacher_layer_forward(...)` 再算 `teacher_layer_output - hidden_states`；现在改成 **teacher 自己完整前向** 得到的 \(X_{l+1}^{T}\) 再减学生 \(X_l^{S}\)。语义上就是 “teacher − student”。

### 0.2 为什么改成 teacher − student 后 layer=2 还爆？

因为 W_block 只决定 **每层初始的闭式解**，它并不能保证 **逐层训练是稳定的**。layer=2 爆炸主要不是 “目标公式错”，而是优化/病态/逐层误差累积问题。第 6 节给出代码级原因和验证方法。

---

## 1. 记号与 hidden state 对齐

设教师和学生都有 \(L\) 层（Qwen3-0.6B-Base：\(L=28\)）。

- \(X_0^{T}=X_0^{S}\)：embedding 输出（`initialize_student_embeddings` 直接复制教师 embedding，`compression.py:246-251`）。
- 教师 `hidden_states[i]` 的含义（HF 约定）：
  - `hidden_states[0]` = embedding 输出；
  - `hidden_states[i]` = 第 \(i-1\) 个 decoder layer 的输出。
- 学生第 \(l\) 层（0-indexed）：
  - 输入：\(X_l^{S}\) = 学生前 \(l\) 层的输出；
  - 输出：\(X_{l+1}^{S} = X_l^{S} + W_l\,B_l^{S}\)；
  - 教师目标：\(X_{l+1}^{T} =\) `teacher_outputs.hidden_states[l+1]`。

所以 stage1 第 \(l\) 层优化的是：

\[
\mathcal{L}_l=\mathrm{MSE}\!\left(X_l^{S}+W_l B_l^{S},\;X_{l+1}^{T}\right)
+\lambda_{\text{bal}}\,\mathcal{L}_{\text{balance}}
+\lambda_{z}\,\mathcal{L}_{z},
\]

其中 \(\lambda_{\text{bal}}=0.01,\ \lambda_z=0.001\)（`bottleneck_moe/config.py:23-24`），
\(B_l^{S}=\) 学生第 \(l\) 层的 bottleneck 特征（见下）。

---

## 2. 学生单层结构 `BottleneckBlock`

代码：`bottleneck_moe/modeling.py:312-331`

```python
residual = hidden_states
attn_output = self.self_attn(self.input_layernorm(hidden_states), ...)
ffn_output, aux_losses = self.mlp(self.post_attention_layernorm(attn_output), use_moe=use_moe)
bottleneck = attn_output + ffn_output
hidden_states = residual + self.block_proj(bottleneck)
return hidden_states, attn_output, bottleneck, aux_losses
```

维度（`config.py:29-34`）：

- `hidden_size = H`（残差流维度）
- `attention_hidden_size = num_attention_heads * head_dim = B`（bottleneck 维度）
- `block_proj: Linear(B, H, bias=False)`（`modeling.py:305-309`）
- `attn_output`：`B`
- `BottleneckFFN.hidden_size = attention_hidden_size = B`（`modeling.py:193`），所以 `ffn_output` 也是 `B`
- `bottleneck = attn_output + ffn_output`：`B`
- `post_attention_layernorm = RMSNorm(B)`（`modeling.py:302-304`）

**注意**：stage1 的 attention 默认冻结（`train_attn=False`），但 `input_layernorm`、`post_attention_layernorm`、`mlp.*`（含 router）、`block_proj` 都是可训练的（因为它们不在 `self_attn` 里，见 `train_stage1.py:124-130`）。

### 2.1 MoE FFN 的特殊性

`BottleneckFFN` 把教师 dense FFN 的权重按 `num_experts=8` 切成连续切片，每个 expert 是切片 `[expert_idx*expert_size : ...]`（`modeling.py:220-231`）。每个 token 用 router 选 `top_k=2` 个切片（`modeling.py:260-290`）。

- `initialize_student_layer` 只复制了 `gate_proj/up_proj/down_proj`（`compression.py:311-318`），**没有从教师初始化 router**；router 保持 `reset_parameters()` 的随机初始化（`modeling.py:214-218`）。
- 因此 stage1 开始时每层 router 都是随机的，需要靠 stage1 的 MSE + balance/z 损失学出来。
- balance loss 定义见 `modeling.py:247-258`，它不是纯 MSE；打印的 `loss` 是二者之和。

---

## 3. prepare 阶段的初始化（stage1 的起点）

入口：`scripts/prepare_student.py` → `build_student_from_teacher` → `initialize_student_layer`。

关键点（`compression.py:253-341`）：

1. `embed_tokens`、`norm`、`lm_head` 从教师复制。
2. 每层按 calibration 选出的 KV group 子集复制 `q/k/v`（GQA 子集保留），`input_layernorm` 复制教师。
3. FFN 用 calibration 统计做低秩映射后复制教师 gate/up/down（`compress_ffn_weights`）。
4. `block_proj` 初始化为教师 `o_proj` 的对应 query 列（`compression.py:333-340`）。
5. 可选 `fit_all_block_projections(..., closed_loop=True)` 对每层 W_block 做一次最小二乘（`prepare_student.py:198-207`）。

**注意**：`post_attention_layernorm` 没有从教师复制（形状是 `B`，教师是 `H`，不一定同形），从 1.0 开始。这是设计取舍，但意味着 stage1 初期这一层的归一化尺度与教师不一致。

---

## 4. stage1 主循环（`scripts/train_stage1.py`）

### 4.1 每个 layer 的流程

```
for layer_idx in range(num_hidden_layers):          # 122
    freeze all student params                        # 123-125
    unfreeze layer[layer_idx] params                 # 126-128
    if not train_attn: freeze layer.self_attn        # 129-130

    if not skip_fit_block:
        fit_block_projection(..., closed_loop=True,  # 132-143
                             use_moe=use_moe,
                             max_batches=fit_block_batches)  # 默认 16

    (可选) DDP 包一层 layer                          # 145-152
    trainable = requires_grad 的参数
    layer_lr = lr_map.get(layer_idx, args.lr) * lr_scale   # 154
    optimizer = AdamW(trainable, lr=layer_lr, weight_decay=...)  # 155-159

    for epoch in epochs_per_layer:                   # 161
        for batch in dataloader:
            # 1) 教师完整前向 + 学生 prefix（no_grad）  # 179-191
            with torch.no_grad():
                teacher_outputs = teacher(input_ids, attention_mask, output_hidden_states=True)
                teacher_hidden  = teacher_outputs.hidden_states[layer_idx+1]
                prefix = student.model(input_ids, attention_mask,
                                       use_moe=use_moe, stop_layer=layer_idx)
                hidden_states = prefix["last_hidden_state"]

            # 2) 位置编码 + causal mask              # 193-203
            # 3) 学生第 l 层 + 损失                   # 205-224
            next_hidden, _, _, aux = train_layer(hidden_states, pos_emb, mask, use_moe=use_moe)
            loss = MSE(next_hidden.float(), teacher_hidden.float())
            if aux is not None:
                loss += 0.01*aux["balance"] + 0.001*aux["z"]

            # 4) 梯度累积 + 裁剪 + step               # 224-244
            (loss / accum_steps).backward()
            ...
            clip_grad_norm_(trainable, max_grad_norm)   # 默认 1.0
            optimizer.step(); optimizer.zero_grad()

        # 5) epoch 结束 flush 剩余累积
    # 6) 保存整份 student 到 output_dir              # 297
```

### 4.2 数据

`build_lm_dataloader(..., shuffle=True, drop_last=True, ...)`（`train_stage1.py:103-120`）。
`epochs_per_layer=1` 表示 **每一层都把数据集过一遍**；28 层就是 28 遍（不是只过一遍）。

### 4.3 保存

- 每层训练结束后都会 `save_student(...)`（`train_stage1.py:293-298`），最终再存一次（`train_stage1.py:301-302`）。
- `student.pt` 里是完整 state_dict，所以中途停掉也能拿到已完成层的权重。

---

## 5. W_block 的闭式拟合到底做了什么

代码：`bottleneck_moe/compression.py:366-452`

### 5.1 采样

对 `max_batches` 个 batch（默认 16）：

```python
prefix = student.model(..., stop_layer=layer_idx)          # X_l^S
hidden_states = prefix["last_hidden_state"]
_, _, bottleneck, _ = student.model.layers[layer_idx](...)  # B_l^S（不含 block_proj）
teacher_next = teacher_outputs.hidden_states[layer_idx + 1] # X_{l+1}^T
target = teacher_next - hidden_states                       # Y = X_{l+1}^T - X_l^S
```

展平并按 `attention_mask` 过滤：

```python
B = bottleneck.reshape(-1, B_dim).float()   # (N, B)
Y = target.reshape(-1, H).float()           # (N, H)
gram  += B^T B                              # (B, B)
cross += B^T Y                              # (B, H)
```

### 5.2 求解

```python
system = gram + ridge * I
W = solve(system, cross)          # (B, H)
block_proj.weight = W.T           # (H, B)
```

于是 `block_proj(B) = B @ W`，最小化 \(\|B W - Y\|_F^2\)。

### 5.3 与训练损失的一致性

训练损失 \(\mathrm{MSE}(X_l^{S}+W B,\ X_{l+1}^{T})\) 等价于 \(\mathrm{MSE}(W B,\ Y)\)。
所以 W_block 拟合的是 **同一目标的线性最小二乘解**，方向是对的。

### 5.4 局限

- W_block 是 **线性** 映射，只能拟合 \(Y\) 在 `B` 张成空间内的分量；残差是压缩/路由/容量误差。
- `ridge=1e-4` 是**绝对值**，没有按 `gram` 尺度归一化。`gram` 的量级约为 `N * Var(B)`（这里 \(N\approx 16\times 32\times 2048\approx 10^6\)），所以 1e-4 几乎等于 0；当 `gram` 病态时 `W` 会非常大。
- `block_proj` 在 stage1 里默认 **仍可训练**，AdamW 会继续改它，可能偏离最小二乘解。

---

## 6. 为什么 layer=2 还会爆：代码级排查清单

先区分两类：

- **初始就大**：fit 完、还没 step，loss 就很大 → W_block 拟合/病态/容量问题。
- **初始正常、越训越大**：优化不稳定（LR、W 范数、router、prefix 漂移）。

当前日志（`train_stage1.py:245-257`）只在 `log_every` 步之后打印，且打印的是 `running_loss/pending`，没有区分 MSE 与 aux，也没有 grad norm。建议先补三个量：`mse`、`aux`、`grad_norm`、`update_ratio=||Δθ||/||θ||`。

### 6.1 嫌疑 1：ridge 太小导致 W 病态

`system = gram + ridge I`（`compression.py:441-443`）。如上，`gram` 约 \(10^6\) 量级，`ridge=1e-4` 可忽略。

验证：

```python
G = gram.cpu()
c = torch.linalg.cond(G)
print("cond(G)=", c.item(), "trace=", G.trace().item())
W = torch.linalg.solve(G + ridge*torch.eye(...), cross)
print("||W||_F=", W.norm().item())
```

处理：

- 把 `RIDGE` 提到 `1e-1 ~ 1e1`（相对 `trace(G)/B` 设），或对 `B` 做标准化后再解。
- 若 `||W||_F` 异常大（比如 > 1e3），layer=2 在未见 batch 上很容易爆。

### 6.2 嫌疑 2：block_proj 继续被 AdamW 改坏

`block_proj` 在 `trainable` 里（`train_stage1.py:153`），`weight_decay` 默认 0。

验证/处理：

- 先试 `--train-attn` 之外再单独冻结 `block_proj`（只训 MLP），或给 `block_proj` 用更小 LR。
- 训练前 N 步冻结 W_block，让 MLP 先适配，再解冻联合微调。

### 6.3 嫌疑 3：LR 太大 / 没有 warmup

`layer_lr` 默认 `1e-4`，所有层相同（除非用 `STAGE1_LR_JSON`），AdamW 且无 warmup。

验证/处理：

- 用刚加的 per-layer LR range test：

```bash
bash scripts/run_lr_range.sh          # 输出 output/lr_recommendations.json
bash scripts/run_stage1.sh            # 自动读取并用 layer_lr，同时在 SwanLab 记录 lr 曲线
```

- 若 range test 的建议明显低于 1e-4，说明当前 LR 在 layer=2 已经过头。
- 可先用 `STAGE1_LR_SCALE=0.5` 保守试。

### 6.4 嫌疑 4：prefix 漂移逐层累积

stage1 每层只优化当前层，prefix 冻结。即使每层局部 loss 很小，\(X_l^{S}\) 与 \(X_l^{T}\) 的偏差会随深度累积，到某一层目标 \(X_{l+1}^{T}-X_l^{S}\) 变得难以由 `B` 线性表示。

验证（在 stage1 循环里加一行）：

```python
drift = (hidden_states - teacher_outputs.hidden_states[layer_idx]).float()
rel = drift.norm() / (teacher_outputs.hidden_states[layer_idx].float().norm() + 1e-9)
print("layer", layer_idx, "prefix_rel_drift", rel.item())
```

若 `rel` 随 layer 快速上升（layer=2 明显增大），说明是逐层误差累积，不是 W_block 公式问题。处理方向：多训练几层/联合训练、对 prefix 做 teacher forcing、或先提升前几层的容量/路由。

### 6.5 嫌疑 5：MoE router 随机 + top-k 切片

- router 随机初始化（`modeling.py:214-218`），教师 dense FFN 被切成 8 片，每 token 只用 2 片。
- `loss` 里包含 `balance` 与 `z`（`modeling.py:247-258`），量级可能远大于 MSE。

验证：

- 打印 `mse` 与 `aux_balance`、`aux_z` 分开看；临时把 `router_aux_loss_coef`、`router_z_loss_coef` 设为 0，确认是否是 aux 在 “爆”。
- 打印每层 `tokens_per_expert` 分布，检查是否塌缩到单一 expert。

### 6.6 嫌疑 6：`post_attention_layernorm` 未从教师初始化

`initialize_student_layer` 没有复制它（`compression.py:253-341`），学生从 `1.0` 开始；而教师该 norm 是训练过的。layer=2 附近如果该 scale 与教师差异大，bottleneck 幅度会偏，W_block 拟合会被迫补偿。

验证：比较 `student.layer[l].post_attention_layernorm.weight` 与教师对应权重（若维度一致），看差异是否随层增大。

### 6.7 嫌疑 7：bf16 + 大尺度 MSE

stage1 的 `next_hidden` 在 autocast 下是 bf16，`teacher_hidden` 也是 bf16，然后 `.float()` 做 MSE（`train_stage1.py:214-221`）。深度越大 hidden 方差越大，MSE 绝对值越大；虽然 AdamW 对梯度尺度不敏感，但 bf16 与超大目标会让方向噪声更大。

可试：对 hidden 做 per-token RMS 归一化后再算 MSE（只用于诊断），或保持 fp32 计算 loss。

---

## 7. 关键超参 / 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `STAGE1_BATCH_SIZE` | 32 | 每卡 stage1 batch |
| `STAGE1_GRAD_ACCUM` | 1 | 梯度累积 |
| `STAGE1_LR` | 1e-4 | 未提供 per-layer JSON 时的 LR |
| `STAGE1_LR_JSON` | 空 | per-layer LR JSON（默认自动用 `LR_TEST_OUTPUT`） |
| `STAGE1_LR_SCALE` | 1.0 | per-layer LR 整体缩放 |
| `STAGE1_EPOCHS_PER_LAYER` | 1 | 每层过几遍数据 |
| `STAGE1_MAX_GRAD_NORM` | 1.0 | 裁剪阈值 |
| `RIDGE` | 1e-4 | W_block 岭回归系数（绝对值） |
| `FIT_BLOCK_BATCHES` | 16 | W_block 拟合采样 batch 数 |
| `TRAIN_ATTN` | 0 | 是否训练 attention |
| `USE_MOE` | 1 | 是否启用 MoE（0 用 dense） |

---

## 8. 复现命令

```bash
# 0) 只测 LR（独立分支，单卡，不污染 student 存档）
bash scripts/run_lr_range.sh

# 1) 完整 stage1（自动读取 output/lr_recommendations.json）
bash scripts/run_stage1.sh

# 2) 若想手动指定/禁用 per-layer LR
STAGE1_LR_JSON=/path/to/lr_recommendations.json bash scripts/run_stage1.sh
STAGE1_LR_JSON=none STAGE1_LR=5e-5 bash scripts/run_stage1.sh
```

诊断 layer=2 时，建议先只跑前 3 层并加日志：

```bash
STAGE1_MAX_STEPS_PER_LAYER=200 bash scripts/run_stage1.sh
```

---

## 9. 代码索引

- 单层结构：`bottleneck_moe/modeling.py:312-331`
- FFN/MoE：`bottleneck_moe/modeling.py:188-290`
- router aux：`bottleneck_moe/modeling.py:247-258`
- 学生 model / stop_layer：`bottleneck_moe/modeling.py:343-399`
- 层初始化：`bottleneck_moe/compression.py:253-341`
- W_block 拟合：`bottleneck_moe/compression.py:366-452`
  - closed-loop 目标：`compression.py:423-427`
  - 岭回归求解：`compression.py:441-451`
- prepare 入口：`scripts/prepare_student.py:198-207`
- stage1 主循环：`scripts/train_stage1.py:122-302`
  - 冻结/解冻：`122-130`
  - W_block 重拟合：`132-143`
  - 前向与损失：`179-224`
  - 裁剪/step/保存：`231-302`
- 默认超参：`scripts/config.sh`
