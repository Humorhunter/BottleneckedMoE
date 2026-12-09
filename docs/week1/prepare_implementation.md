# Prepare 阶段实现说明 + 与 Stage1（teacher − student）的一致性分析

本文描述 `scripts/prepare_student.py` 从头到尾做了什么，并重点分析：stage1 的 W_block 目标改成 `teacher_next − student_prefix` 之后，prepare 里的 **attention GQA/KV group 选取**（`select_group_indices`，也就是你说的 CGA）以及 FFN 压缩是否要跟着改。

---

## 0. 结论先行

- **要对应，但只需改一部分。** 当前 prepare 与 stage1 在“目标”和“prefix 模式”上确实不一致，见第 8 节对比表。
- 最关键的错配是 **prepare 闭环统计的 target**：
  - 现在：`teacher_layer(X_l^S) − X_l^S`（把教师第 l 层作用在学生输入上）
  - stage1：`X_{l+1}^T − X_l^S`（教师自己完整前向的下一层 hidden 减学生 prefix）
  - 两者只在 `X_l^S == X_l^T` 时相等；有 prefix 漂移时不同。
- 第二个错配是 **prefix 的 `use_moe`**：
  - prepare 闭环统计用 `use_moe=False`（dense）
  - prepare 的 W_block fit 和 stage1 都用 `use_moe=True`（MoE）
  - 这会让 group 选取/FFN 压缩看到的 `X_l^S` 和 stage1 实际看到的不一样。
- 影响范围：
  - `GROUP_TARGET=block`：target 和 `use_moe` 都影响选取。
  - `GROUP_TARGET=attn`：target 改不改不影响选取（它用的是 `attn_post`），但 `use_moe` 仍影响。
  - FFN 压缩 `compress_ffn_weights`：与 target 无关（只依赖特征和教师 FFN 输入），但受 `use_moe` 影响。
  - W_block fit：prepare 已经是 `closed_loop=True, use_moe=True`，**已经和 stage1 对齐**。
- 建议：把 prepare 闭环统计改成和 stage1 同一套 `(X_l^S, X_{l+1}^T − X_l^S, use_moe=True)`，至少先统一 `use_moe`。第 9 节给了改法。

---

## 1. 入口与两种模式

入口：`scripts/prepare_student.py`（`run_prepare.sh` 调用）。

参数（`prepare_student.py:39-70`）里最关键：

- `--keep-groups`：保留多少个 KV head（GQA 压缩率）
- `--group-target block|attn`：选 group 时拟合 “整个 block 残差” 还是 “attention 输出”
- `--closed-loop`：是否用闭环统计（`CLOSED_LOOP=1` 默认开启，`config.sh:53`）
- `--num-batches`：统计用多少 batch（默认 64）
- `--fit-block-batches`：W_block 拟合用多少 batch（默认 16）
- `--ridge`：group 选取 / FFN 映射 / W_block 共用的岭系数
- `--use-narrow-oproj`：学生 self-attn 是否加一个窄 o_proj（默认不加，由 block_proj 承担）

两条分支（`prepare_student.py:115-210`）：

```
if args.closed_loop:
    逐层：collect_closed_loop_layer_stats → select_group_indices
          → initialize_student_layer → fit_block_projection
else:
    一次性：collect_calibration_stats → select_group_indices
          → build_student_from_teacher → fit_all_block_projections
```

---

## 2. 公共准备

1. 加载教师（bf16/fp16/fp32 由 `--dtype`），`eval()` + 冻结。
2. `build_lm_dataloader(..., shuffle=False, drop_last=True)`（`prepare_student.py:94-112`）。
   prepare 用**固定顺序**的数据，保证统计稳定。
3. `infer_student_config(teacher.config, keep_groups, num_experts, top_k, use_narrow_oproj)`（`compression.py:48-82`）：
   - `hidden_size = teacher.hidden_size`
   - `num_attention_heads = keep_groups * (teacher.num_heads / teacher.num_kv_heads)`
   - `num_key_value_heads = keep_groups`
   - 其余（head_dim、intermediate_size、rope、norm eps 等）沿用教师
   - `attention_hidden_size = num_attention_heads * head_dim` = 压缩后的 bottleneck 维度。

---

## 3. 统计量：`LayerCalibrationStats`

定义在 `bottleneck_moe/calibration.py:9-41`。每个 layer 收集：

| 张量 | 形状 | 含义 |
|---|---|---|
| `group_gram` | `(G, G)` | `G = teacher.num_heads * head_dim` 的 attention 输出（o_proj 之前）的二阶矩 |
| `group_cross_block` | `(G, H)` | `G^T · (block_target)` |
| `group_cross_attn` | `(G, H)` | `G^T · (attn_output)` |
| `group_cross_ffnin` | `(G, H)` | `G^T · (ffn_input)` |
| `block_gram` | `(H, H)` | `block_target^T · block_target` |
| `attn_gram` | `(H, H)` | `attn_output^T · attn_output` |
| `ffn_out_gram` | `(H, H)` | `ffn_output^T · ffn_output` |
| `ffn_out_sum` | `(H,)` | `sum(ffn_output)` |
| `count` | int | token 数 |

`H = teacher.hidden_size`，`G = teacher.num_heads * head_dim`；KV group 数 `K = teacher.num_kv_heads`。

### 3.1 开环 `collect_calibration_stats`（`calibration.py:119-238`）

- 教师完整前向一次，用 forward hook 抓每层：
  - `attn_pre`：`o_proj` 的输入 = 每个 query head 的 attention 输出（拼接后 `G` 维）
  - `attn_post`：`o_proj` 的输出（`H` 维）
  - `ffn_in`：`mlp` 的输入（`H` 维）
  - `ffn_out`：`mlp` 的输出（`H` 维）
- `block_target = teacher.hidden_states[l+1] − teacher.hidden_states[l]`（`calibration.py:204`）
- 把 `attn_pre` reshape 成 `(B,T,K,num_kv_groups*head_dim)`，即按 KV head 分组；每个 group 内是该 KV head 对应的一组 query head 的输出。
- 按 `attention_mask` 过滤 padding token 后累加 Gram/cross。

### 3.2 闭环 `collect_closed_loop_layer_stats`（`calibration.py:240-372`）

- `prefix = student.model(..., use_moe=False, stop_layer=layer_idx)`（`calibration.py:296-302`）→ **dense prefix** 的 \(X_l^S\)。
- 用 `teacher_layer_forward(teacher, teacher_layer, X_l^S, ...)` 把**教师第 l 层作用在学生输入**上（`calibration.py:311-318`）。
- `block_target = layer_output − hidden_states`（`calibration.py:319`）。
- hook 抓到的是“教师层作用在学生输入上”的 `attn_pre/attn_post/ffn_in/ffn_out`。
- 返回 `CalibrationStats(layers=[layer_stats], num_layers=1, ...)`，供当前层使用。

**注意**：闭环统计**没有**重新跑教师完整 forward，所以它不知道教师自己轨迹的 \(X_{l+1}^T\)，只能用 \(T_l(X_l^S)\) 近似。

### 3.3 多卡 reduce / 保存

`CalibrationStats.reduce()`（`calibration.py:78-105`）对所有统计量 `all_reduce_sum`；`save()` 存到 `calibration_stats.pt`。prepare 最后可选保存（`prepare_student.py:218-219`）。

---

## 4. Attention GQA / KV group 选取

代码：`bottleneck_moe/compression.py:85-143`

### 4.1 候选

`keep_groups = keep`，共 `K = num_kv_heads` 个 KV head，枚举所有 `C(K, keep)` 组合（`compression.py:106`）。

`_group_indices(groups, num_kv_groups, head_dim)`（`compression.py:85-95`）把 group 索引映射到 `attn_pre`（`G` 维）里的行区间：

```
group g  →  rows [g*num_kv_groups*head_dim : (g+1)*num_kv_groups*head_dim]
```

### 4.2 目标

- `--group-target attn`：`cross = group_cross_attn`，`target_gram = attn_gram`（拟合 attention 输出）
- `--group-target block`（默认）：`cross = group_cross_block`，`target_gram = block_gram`（拟合整个 block 残差）

### 4.3 求解与打分

对每个候选子集 `S`：

```python
sub_gram  = group_gram[S, S]           # (g, g)
sub_cross = cross[S]                   # (g, H)
W = solve(sub_gram + ridge*I, sub_cross)   # (g, H)
residual = trace(target_gram) - (W * sub_cross).sum()
```

`residual` 是最小二乘投影后的残差能量（越小越好）；取最小者作为该层选中的 group（`compression.py:128-143`）。

**关键理解**：
- 这是在用“**教师**的 attention 输出（在被喂入的 hidden 上）”线性重构目标；
- 选的是“哪几个 KV head 的输出最能解释目标”；
- 它不是在实际训练学生 attention，也没有考虑学生 prefix 的真实漂移（见第 8 节）。

---

## 5. 学生层初始化

代码：`bottleneck_moe/compression.py:231-341`

对每层：

1. `input_layernorm.weight` ← 教师。
2. `q/k/v`：按选中的 query heads / KV heads 从教师行切片复制（`_select_rows`）。
3. `q_norm/k_norm` ← 教师（若存在）。
4. FFN 压缩（`compress_ffn_weights`，`compression.py:146-228`）：
   - `mapping = solve(group_gram[S,S] + ridge, group_cross_ffnin[S])`：用选中的 group 输出线性重构教师的 `ffn_input`。
   - `gate_weight = teacher_gate @ mapping.T`，`up_weight = teacher_up @ mapping.T`：把教师 gate/up 搬到 group 子空间。
   - down：对 `ffn_out` 做协方差 PCA，取前 `rank = min(bottleneck_size, H)` 个特征向量，`down_weight = projection @ teacher_down`；不足补零。
5. `block_proj.weight` ← 教师 `o_proj[:, query_columns]`（`compression.py:333-340`）。
6. 若 `use_narrow_oproj`：学生 `self_attn.o_proj = I`。

**没有复制的东西**：
- `post_attention_layernorm`（形状是 bottleneck 维，教师是 H 维，不一定同形），从 1.0 开始。
- `mlp.router.weight`：保持随机初始化（`modeling.py:214-218`），stage1 才训练。

---

## 6. prepare 里的 W_block 拟合

- 闭环分支：每层 `initialize_student_layer` 后立刻 `fit_block_projection(..., closed_loop=True, ...)`（`prepare_student.py:150-163`）。
- 开环分支：所有层初始化后 `fit_all_block_projections(...)`（`prepare_student.py:198-207`）；该函数默认 `closed_loop=True, use_moe=True`（`compression.py:454-476`）。

也就是说，**W_block 在 prepare 里已经用的是 teacher-own 的 closed-loop 目标**（与 stage1 一致），但 **group 选取/FFN 压缩用的统计并不一定同源**。

---

## 7. 输出

- `${PREPARE_DIR}/student.pt`：`config`、`group_indices`、`state_dict`、`extra`（`group_errors, keep_groups, teacher, closed_loop`）。
- `${PREPARE_DIR}/calibration_stats.pt`（除非 `--no-save-stats`）。
- SwanLab run `prepare`：每层 `group_error`、最终若干结构超参。

---

## 8. 与 stage1（teacher − student）的一致性分析

### 8.1 当前各处用的目标 / prefix 模式

| 环节 | prefix | 目标 |
|---|---|---|
| prepare 开环统计 | 教师自己的 hidden | \(X_{l+1}^{T} - X_l^{T}\)（教师残差） |
| prepare 闭环统计 | 学生 prefix，`use_moe=False`（dense） | \(T_l(X_l^{S}) - X_l^{S}\)（教师层作用于学生输入） |
| prepare W_block fit | 学生 prefix，`use_moe=True` | \(X_{l+1}^{T} - X_l^{S}\) |
| stage1 W_block fit | 学生 prefix，`use_moe=True` | \(X_{l+1}^{T} - X_l^{S}\) |
| stage1 训练 | 学生 prefix，`use_moe=True` | \(\mathrm{MSE}(X_l^S + W B,\ X_{l+1}^{T})\) |

**结论**：W_block 已经对齐；**prepare 闭环统计没有对齐**（目标不同 + `use_moe` 不同）。

### 8.2 目标差异有多大

记 \(X_l^S\) 为当前学生 prefix，\(X_l^T\) 为教师该层输入，\(T_l(\cdot)\) 为教师第 l 层。

- prepare 闭环目标：\(Y^{\text{prep}} = T_l(X_l^S) - X_l^S\)
- stage1 目标：\(Y^{\text{stage1}} = X_{l+1}^T - X_l^S = T_l(X_l^T) - X_l^S\)

两者之差：

\[
Y^{\text{stage1}} - Y^{\text{prep}} = T_l(X_l^T) - T_l(X_l^S)
\]

即“教师层在教师输入和学生输入上的输出差”。prefix 漂移越大，这个差越大。layer 越深、前面层拟合越差，这个差越大——这正好和你在 layer=2 看到的现象方向一致（如果你用的是闭环统计选 group）。

### 8.3 对 attention group 选取的影响

- 用 `--group-target attn`：选取用的是 `attn_post`/`attn_gram`，与 block target 无关，所以 **目标改动不影响选取**；但 `use_moe` 改变 \(X_l^S\)，仍然影响。
- 用 `--group-target block`（默认）：`group_cross_block` 和 `block_gram` 都随目标改变，**选取会变**。如果 prefix 漂移项 \(T_l(X_l^T)-T_l(X_l^S)\) 与某些 head 输出强相关，选出的 group 可能偏离“教师自己的注意力结构”。

### 8.4 对 FFN 压缩的影响

`compress_ffn_weights` 只用 `group_gram` 和 `group_cross_ffnin`（特征 → 教师 ffn_input 的线性映射），**不用 block target**。所以：
- 目标改动不影响 FFN 映射；
- `use_moe` 改动会通过 \(X_l^S\) 影响。

### 8.5 一个容易被忽略但很重要的点

对于 GQA，**每个 query head 只使用它对应的那个 KV head**。学生保留整组 KV head 并复制对应 q/k/v/norm 后，在**相同输入**上，学生保留的那些 head 的 attention 输出与教师对应 head **完全一致**。因此：
- 用“教师层作用在 \(X_l^S\) 上”的 `attn_pre` 作为特征，实际上就是学生保留 head 在 \(X_l^S\) 上的输出（数值上等价），这个近似是合理的；
- 真正不一致的是 **输入 \(X_l^S\) 的生成方式**（`use_moe`）和 **target 的定义**。

### 8.6 应该怎么对应？

推荐按“stage1 是基准”来对齐：

1. **统一 `use_moe`**：把 `collect_closed_loop_layer_stats` 的 `use_moe=False` 改成可配置，并在 prepare 里传与 stage1 相同的值（默认 `True`）。这是影响最大、改动最小的一项。
2. **统一 target**：把闭环统计的 `block_target` 改成 \(X_{l+1}^{T} - X_l^{S}\)（教师自己完整前向的 `hidden_states[l+1]` 减学生 prefix），而不是 \(T_l(X_l^S)-X_l^S\)。
3. **保留特征来源**：`attn_pre/attn_post/ffn_in/ffn_out` 仍从“教师层作用在 \(X_l^S\)”上抓（8.5 说明它对保留 head 是等价的），只改 target。
4. 如果不想改 target，也可以反过来把 stage1 的 W_block 改回 \(T_l(X_l^S)-X_l^S\)，让所有环节都统一在“局部教师层”语义；但这与你想要的 teacher-own 目标相反。
5. 开环模式（`CLOSED_LOOP=0`）下，选取用教师开环统计，而 W_block 已经是 closed-loop；如果坚持开环选取，至少要让 `use_moe` 与 stage1 一致，并接受 target 的近似。

---

## 9. 建议的最小改动（伪代码）

`bottleneck_moe/calibration.py` 的 `collect_closed_loop_layer_stats`：

```python
def collect_closed_loop_layer_stats(..., use_moe: bool = True):
    ...
    for batch in dataloader:
        # 学生 prefix（与 stage1 相同模式）
        prefix = student.model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_moe=use_moe, stop_layer=layer_idx,
        )
        hidden_states = prefix["last_hidden_state"]

        # 教师自己完整前向，拿 X_{l+1}^T
        teacher_out = teacher(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, use_cache=False,
        )
        teacher_next = teacher_out.hidden_states[layer_idx + 1]

        # 特征仍从“教师层作用在 X_l^S”上抓（hook 已注册）
        _ = teacher_layer_forward(teacher, teacher_layer, hidden_states, causal_mask, position_ids)

        block_target = teacher_next - hidden_states   # 与 stage1 对齐
        ...
```

`scripts/prepare_student.py`：

```python
layer_stats = collect_closed_loop_layer_stats(
    teacher, student, dataloader, layer_idx,
    max_batches=args.num_batches, device=device,
    use_moe=use_moe,          # 新增，和 stage1 用同一个开关
)
...
fit_block_projection(..., closed_loop=True, use_moe=use_moe, ...)
```

并在 `prepare_student.py` 增加 `--no-moe`，`run_prepare.sh` 按 `USE_MOE` 传入。

**代价**：闭环统计现在每层会多一次教师完整 forward（原本 28 层×28 次），建议把教师 hidden states 在 `max_batches` 上**缓存一次**跨层复用，否则 prepare 会明显变慢。

---

## 10. 代码索引

- prepare 入口/分支：`scripts/prepare_student.py:115-210`
- config 推断：`bottleneck_moe/compression.py:48-82`
- 开环统计：`bottleneck_moe/calibration.py:119-238`
  - block target：`calibration.py:204`
- 闭环统计：`bottleneck_moe/calibration.py:240-372`
  - `use_moe=False`：`calibration.py:301`
  - block target：`calibration.py:319`
- group 选取：`bottleneck_moe/compression.py:85-143`
  - 候选与打分：`compression.py:106-143`
- FFN 压缩：`bottleneck_moe/compression.py:146-228`
- 层初始化：`bottleneck_moe/compression.py:231-341`
- W_block 拟合：`bottleneck_moe/compression.py:369-476`
- stage1 对应：`scripts/train_stage1.py:122-302`；`bottleneck_moe/compression.py:423-427`
