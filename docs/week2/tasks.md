# Prepare / Stage1 / Stage2 三阶段任务与数据流

> 本文按**当前仓库代码**说明，不以 `docs/week1/` 里的旧实现说明为准。
> 当前关键默认值：`KEEP_GROUPS=2`、`NUM_EXPERTS=8`、`TOP_K=2`、`GROUP_TARGET=block`、`CLOSED_LOOP=1`、28 层 Qwen3-0.6B-Base。

---

## 0. 一页结论

| 阶段 | 主要任务 | 训练/更新什么 | Teacher 是否参与 | 主要损失 |
|---|---|---|---|---|
| Prepare | 从 teacher 构造压缩 student | 不训练，闭式统计/最小二乘初始化 | 是，teacher 冻结 | 线性重构误差 + PCA/最小二乘，不是正确率 |
| Stage1 | 逐层 hidden-state 蒸馏 | student 每层的 MLP/router/block_proj/layernorm；默认冻结 attention | 是，teacher 冻结 | 每层 masked MSE + router aux |
| Stage2 | 整模型端到端蒸馏/微调 | student 全部参数，包括 attention | 是，teacher 冻结 | CE + KL + 全部层 hidden MSE + router aux |

一句话：

- **Prepare 选结构并初始化。**
- **Stage1 每个 batch 依次过 28 层，每层用自己的 loss 单独反传；层与层之间 detach。**
- **Stage2 整个 batch 一次前向、一个总 loss、一次反传穿过全部 28 层。**

---

## 1. Prepare 阶段

入口：

```text
scripts/run_prepare.sh
  -> scripts/prepare_student.py
  -> bottleneck_moe/calibration.py
  -> bottleneck_moe/compression.py
```

### 1.1 Prepare 做什么

按当前代码，默认 `CLOSED_LOOP=1` 的流程是：

1. 加载 teacher，冻结参数，`eval()`。
2. 加载固定顺序的数据：`shuffle=False`，默认最多 `PREPARE_BATCHES=64` 个 batch。
3. 推断压缩后的 student 结构：
   - `hidden_size` 保持 teacher 的 hidden size；
   - `num_key_value_heads = KEEP_GROUPS = 2`；
   - `num_attention_heads = keep_groups * (teacher.num_heads / teacher.num_kv_heads)`；
   - FFN 仍保持 teacher 的 `intermediate_size`，但切成 `NUM_EXPERTS=8` 个 expert；
   - 每个 token 动态选 `TOP_K=2` 个 FFN expert。
4. 逐层收集 calibration 统计。
5. 每层独立选择保留哪 2 个 KV group。
6. 每层初始化 student：
   - 复制选中的 q/k/v；
   - 用最小二乘把 teacher FFN 映射到选中的 group 子空间；
   - 用 PCA 压缩 FFN down 方向；
   - `block_proj` 先用 teacher 的 `o_proj` 对应列初始化；
   - 可选再跑 `fit_block_projection` 做闭式 W_block 拟合。
7. 保存：

```text
output/<run_id>/prepare/student.pt
output/<run_id>/prepare/calibration_stats.pt
```

### 1.2 是不是 attention 的 “8 选 2”？

**是，但要精确说：是 8 个 KV group 中选 2 个，不是 8 个 query head 中选 2 个。**

Qwen3-0.6B-Base 的 GQA 结构是 8 个 KV head；每个 KV group 对应若干个 query head。代码枚举：

```python
candidates = list(itertools.combinations(range(num_kv_heads), keep_groups))
```

也就是：

```text
C(8, 2) = 28 种候选
```

每一层分别从 28 种组合中选一个，所以不同层可以选不同的 group。

如果配置里 `num_kv_heads` 不是 8，则候选数是：

```text
C(num_kv_heads, KEEP_GROUPS)
```

注意：`NUM_EXPERTS=8`、`TOP_K=2` 是 **FFN MoE 的 8 个 expert 中动态选 2 个**，与 attention 的 8 选 2 不是一回事。

### 1.3 根据正确率还是 loss 选？

**不是正确率，也不是语言模型 CE loss。**

它用的是**线性最小二乘重构误差**，可以理解为一种 MSE 型 loss：

- 不训练、不反传；
- 对每层枚举所有候选 group 组合；
- 用候选 group 的输出线性重构目标 hidden；
- 取重构残差最小的组合。

当前默认 `GROUP_TARGET=block`。在 closed-loop 下：

```text
X_l^S        = student 前 l 层的输出
X_{l+1}^T    = teacher 自己完整前向的第 l+1 层 hidden
Y            = X_{l+1}^T - X_l^S
```

用 teacher 第 l 层作用在 `X_l^S` 上抓到的 attention group 输出作为特征 `G`，对候选子集 `S` 解：

```text
W_S = (G_S^T G_S + ridge * I)^(-1) G_S^T Y
residual_S = trace(Y^T Y) - (W_S * G_S^T Y).sum()
```

选择 `residual_S` 最小的候选。

所以它是：

- **逐层独立**选择；
- 目标是连续 hidden 向量，不是分类标签；
- 优化的是**重构残差/least-squares loss**；
- 不是准确率，也不是训练时的 teacher-student loss。

如果设 `GROUP_TARGET=attn`，则目标换成 teacher 的 attention 输出 `attn_post`，仍然是线性重构误差。

### 1.4 FFN 也有 “8 选 2”，但不是 prepare 固定选

FFN 是 8 个 expert，每个 token 在运行时由 router 选 top-2 个 expert。

- 这个 top-2 是**每个 token 动态变化**的；
- router 在 prepare 里不从 teacher 初始化，保持随机；
- router 主要在 stage1/stage2 训练。

而 attention 的 2 个 KV group 是 **prepare 每层固定选出来的**，之后写入 `group_indices`。

### 1.5 Prepare 里还有 W_block 拟合

`fit_block_projection` 对每层做一次闭式最小二乘：

```text
B = student 当前层的 bottleneck 输出
Y = teacher_next - student_prefix
W = (B^T B + ridge * I)^(-1) B^T Y
```

这个和 stage1 的 W_block 目标一致。

### 1.6 Prepare 的 teacher 计算和时长

Prepare 默认 closed-loop，会**逐层**收集统计：

- 每层 `PREPARE_BATCHES=64` 个 batch；
- 每层 `FIT_BLOCK_BATCHES=16` 个 batch 做 W_block 拟合；
- 每个 batch 都要跑 teacher 前向，且逐层循环，所以 teacher 会被重复很多次。

但 prepare 没有反传、没有 optimizer，通常仍明显短于 stage1。具体时长取决于数据加载、batch 大小、`PREPARE_BATCHES`、`FIT_BLOCK_BATCHES` 和层数。

---

## 2. Stage1 阶段

入口：

```text
scripts/run_stage1.sh
  -> scripts/train_stage1.py
```

输入：

```text
output/<run_id>/prepare/student.pt
```

### 2.1 是不是 teacher-student？

**是，但它是 hidden-state 的逐层蒸馏，不是 logits KD。**

- teacher 冻结，`no_grad`；
- student 从 prepare 的压缩结构开始；
- 默认 `TRAIN_ATTN=0`，即 student 的 `self_attn` 冻结；
- 训练的是每层的：
  - `mlp`（包括 router）；
  - `block_proj`；
  - `input_layernorm`；
  - `post_attention_layernorm`。

### 2.2 数据流：一个 batch 依次过 28 层

当前 stage1 主循环是：

```text
一个 batch
  -> student embedding
  -> teacher embedding
  -> for layer 0..27:
       teacher_next = teacher_layer_l(teacher_current)
       student_next = student_layer_l(student_current)
       loss_l = MSE(student_next, teacher_next) + router_aux
       loss_l.backward()
       teacher_current = teacher_next
       student_current = student_next.detach()
  -> 所有层 optimizer step
```

关键点：

- 一个 batch **确实依次经过全部 28 层**；
- teacher 也是按层顺序走 teacher 自己的 hidden 轨迹；
- 每层 loss **只反传到当前层**，因为：

```python
current_student = student_next.detach()
```

- 每层有**独立的 optimizer**；
- 28 层在同一个 batch 内都算 loss、都反传，然后在循环结束后一起 step；
- 不是 “layer0 把整个 dataset 过一遍，再 layer1 过一遍”；
- 不是端到端穿过 28 层反传。

所以你的理解基本正确：

> 每块数据依次经过 28 层，每一层内的 loss 自己 bp。

更准确地说：**同一个 batch 内，28 层各自算 loss、各自 bp；层间 hidden detach；所有层共享同一个 batch 的前向数据。**

### 2.3 Stage1 loss

第 l 层：

```text
L_l = masked_MSE(student_next, teacher_next)
      + 0.01 * balance_loss
      + 0.001 * z_loss
```

其中：

- `teacher_next` 是 teacher 自己第 l 层的输出；
- `student_next` 是 student 第 l 层输出；
- padding 被 `attention_mask` 屏蔽；
- router aux 只对 MoE FFN 生效。

### 2.4 Stage1 显存里存什么

主要存：

- teacher 全部参数（冻结，bf16）；
- student 全部参数（fp32 / 训练 dtype）；
- 每层 trainable 参数的梯度；
- 每层 optimizer 状态（AdamW 的 exp_avg / exp_avg_sq）；
- DDP 每层的 bucket / 通信缓冲；
- 当前层的中间激活；
- `teacher_current`、`student_current` 两份 hidden；
- 当前层的 loss 图。

因为层间 `detach`，**不需要保存全部 28 层的完整反传图**。这是 stage1 比 stage2 省显存的核心原因。

### 2.5 Stage1 teacher 会重复计算吗

- 每个 batch 跑一次 teacher 的 28 层顺序前向；
- 不是每层单独重新跑一遍完整 teacher；
- teacher 没有跨 step 缓存，每个 batch 都重新算；
- teacher 无梯度，只保留当前 hidden，不保存全部 29 个 hidden states。

### 2.6 Stage1 时长

当前配置大概是：

```text
STAGE1_BATCH_SIZE=256
NPROC_PER_NODE=8
SEQ_LEN=2048
tokens/step ≈ 4.19M
```

你当前观测到约 3800 step、预计 13h 左右，但还没跑完一个 epoch。

---

## 3. Stage2 阶段

入口：

```text
scripts/run_stage2.sh
  -> scripts/train_stage2.py
```

输入：

```text
output/<run_id>/stage1/student.pt
```

### 3.1 Stage2 数据流与 Stage1 的区别

Stage2 是整模型端到端：

```text
一个 batch
  -> teacher 完整前向一次，output_hidden_states=True
  -> student 完整前向一次，output_hidden_states=True
  -> 计算总 loss
  -> loss.backward() 一次，穿过全部 28 层
  -> 一个 optimizer step
```

和 stage1 的核心区别：

| 项目 | Stage1 | Stage2 |
|---|---|---|
| 前向 | 逐层循环 | 整个 student 一次前向 |
| 层间 hidden | `detach` | 保留在计算图中 |
| 反传 | 每层 loss 独立 bp | 一个总 loss 一次 bp 穿过全部层 |
| optimizer | 每层一个 | 整个模型一个 |
| attention | 默认冻结 | 全模型训练，attention 也训练 |
| teacher hidden | 只保留当前层 | 保留全部 29 个 hidden states |
| logits | 不计算 | teacher/student logits 都计算 |
| 显存 | 低很多 | 高很多 |

### 3.2 Stage2 loss

当前代码：

```text
loss = CE(student_logits, labels)
     + alpha * KL(student_logits, teacher_logits)
     + beta * sum_l hidden_decay^l * MSE(student_hidden[l], teacher_hidden[l])
     + router_balance_coef * balance
     + router_z_coef * z
```

默认：

```text
alpha = 0.5
beta = 0.1
temperature = 1.0
hidden_decay = 1.0
```

注意：

- 这里同时有 **logits KL** 和 **hidden MSE**；
- 是完整语言模型 loss，不是 stage1 的逐层 MSE；
- 最后一层 hidden 的代码有特殊处理，使用 student 的 `last_hidden_state` 对 teacher 的 `hidden_states[-1]`。

### 3.3 Stage2 显存里存什么

Stage2 明显更吃显存，主要存：

- teacher 全部参数；
- teacher 全部 29 个 hidden states（`output_hidden_states=True`）；
- teacher logits；
- student 全部参数；
- student 全部 29 个 hidden states；
- student logits；
- 全部 28 层的中间激活，用于一次反传；
- 全部参数梯度；
- 一个 AdamW 的 optimizer 状态；
- 整个模型的 DDP bucket / 通信缓冲。

其中 logits 很大：

```text
B * T * vocab_size
```

Qwen3 vocab 约 15 万，`T=2048` 时单份 logits 就非常占显存，teacher/student 各一份，所以 stage2 的 batch 往往远小于 stage1，自动 probe 才会比较小。

### 3.4 Stage2 teacher 会重复计算吗

- 每个 batch 只跑一次 teacher 完整前向；
- 不是每层重复跑；
- 但每个 step 都重新计算 teacher，没有跨 step 缓存；
- 因为 `output_hidden_states=True`，teacher 的全部 hidden 都保留下来，显存占用比 stage1 高很多。

### 3.5 Stage2 预计时长和 Stage1 比较

不能直接用 step 数比较，因为 stage2 的 batch 和每步成本都不同。

按**相同 token / 相同 epoch** 比较：

- stage1 每 token 只做逐层 local MSE，层间 detach，不跑 lm_head，不算 KL；
- stage2 要做完整 student 反传、attention 反传、teacher/student logits、KL、所有层 hidden MSE；
- 所以 stage2 **每 token 明显更贵**；
- 加上 logits 和全层激活导致显存更大、batch 更小，GPU 利用率也可能更低。

因此在相同数据量和相同 epoch 下，**stage2 预计不会比 stage1 快，通常会明显更慢**。具体是 1.5x、2x 还是更多，必须看：

- stage2 probe 出来的 batch；
- `STAGE2_MAX_STEPS` 是否设置；
- 是否只跑部分层/部分数据；
- 实际 token 预算。

prepare 则通常明显短于 stage1，但因为它逐层重复跑 teacher，不能忽略。

---

## 4. 三阶段对比总表

| 项目 | Prepare | Stage1 | Stage2 |
|---|---|---|---|
| 是否训练 | 否 | 是 | 是 |
| teacher | 冻结 | 冻结 | 冻结 |
| student 初始化 | 从 teacher 压缩构造 | 读 prepare/student.pt | 读 stage1/student.pt |
| attention | 选 2 个 KV group 并复制 | 默认冻结 | 参与训练 |
| FFN | 压缩 + 8 expert 初始化 | 训练 MLP/router | 训练全部 |
| 数据流 | 逐层统计 + 拟合 | 每 batch 依次过 28 层，层间 detach | 每 batch 整模型一次前向/反传 |
| loss | 最小二乘重构 + PCA | 逐层 MSE + aux | CE + KL + 全层 MSE + aux |
| BP | 无 | 每层独立 bp | 一次总 bp |
| 显存 | 中 | 中低 | 最高 |
| teacher 重复 | 每层重复很多次 | 每 batch 一次，逐层走 | 每 batch 一次，保留全部 hidden |
| 预计时长 | 通常短于 stage1 | 当前约 13h/3800 step | 同 token 下通常比 stage1 更慢 |

---

## 5. 直接回答你的问题

### Q1：Prepare 是不是 attention 组 8 选 2？

是。准确说是 **8 个 KV group 中选 2 个**，每层独立选，候选数是 `C(8,2)=28`。不是 8 个 query head 选 2 个，也不是 FFN 的 8 expert 选 2。

### Q2：根据正确率还是 loss 选的？什么 loss？

不是正确率，也不是语言模型 CE。是**线性最小二乘重构误差**：用候选 group 的输出线性重构 block/attention 目标，取残差最小的组合。闭式求解，不反传。

### Q3：Stage1 是 teacher-student 吗？

是，teacher 冻结，student 学 teacher 的逐层 hidden；默认只训练 MLP/router/block_proj/layernorm，attention 冻结。

### Q4：数据流是不是每块数据依次经过 28 层，然后每层 loss 自己 bp？

是。当前代码确实是一个 batch 依次过 28 层，每层算 MSE + aux，并立即 `loss.backward()`；层间 `student_next.detach()`，所以每层梯度只进当前层。所有层在同一个 batch 内更新，不是逐层扫完整数据集。

### Q5：Stage2 数据流有什么区别？

Stage2 是整模型一次前向、一个总 loss、一次反传穿过所有层；同时算 CE、logits KL、所有层 hidden MSE；attention 也训练。

### Q6：显存里存什么？

- Stage1：teacher/student 参数、每层梯度/optimizer、当前层激活、当前两份 hidden；不保留全层反传图。
- Stage2：teacher/student 全部 hidden、teacher/student logits、全层激活、全参数梯度/optimizer；显存大得多，batch 通常更小。
- Prepare：teacher、calibration 统计矩阵、逐层临时特征；无 optimizer/反传。

### Q7：teacher 会重复计算吗？

- Prepare：会，逐层统计/拟合时反复跑 teacher。
- Stage1：每个 batch 跑一次 teacher 顺序前向，不是每层各跑一遍完整 teacher。
- Stage2：每个 batch 跑一次 teacher 完整前向，并保留全部 hidden；不跨 step 缓存。

### Q8：Stage2 预计时长和 Stage1 比较？

同 token/同 epoch 下，stage2 每 token 更贵，通常比 stage1 更慢；具体倍数取决于 probe batch、显存和 `STAGE2_MAX_STEPS`。prepare 通常比 stage1 短，但会重复 teacher 前向。
