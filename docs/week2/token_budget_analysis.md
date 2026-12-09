# Stage1 Token / Step / Epoch 预算分析（修正版）

> 重要：如果旧 run 确实正常结束，且 `DATASET/SEQ_LEN/MAX_SAMPLES` 完全一致，那么旧 run 的每步实际 token 不一定等于 `16*8*2048`；它还可能受 `STAGE1_GRAD_ACCUM`、旧代码的 pass 结构、DDP 采样等影响。最终以新增的 `[stage1][data] tokens_per_epoch` / `tokens_per_step` 输出为准。

当前 `scripts/config.sh` 的 stage1 默认值：

```text
SEQ_LEN=2048
NPROC_PER_NODE=8
STAGE1_GRAD_ACCUM=1
STAGE1_BATCH_SIZE=256
STAGE1_EPOCHS_PER_LAYER=1
STAGE1_MAX_STEPS_PER_LAYER=""   # 未设置
MAX_SAMPLES=""                  # 未设置
DATA_MODE=direct
```

所以你现在的 `256*8` 就是当前默认。

## 1. 先给结论

- 旧配置 `16*8`、18840 step 只看了约 **4.94B** 个 token 位置，不等于数据集只有 4.94B。
- 如果 `DATASET` 真是 FineWeb-Edu 10BT，原始 token 约 10B；`per-document padding` 之后，一个 epoch 的位置数只会 **大于等于 10B**。
- 因此旧 run 的 4.94B **不可能是完整跑完 10B 数据的一个 epoch**。旧 run 要么中途停了，要么设置了 `MAX_SAMPLES` / `MAX_STEPS`，要么用的不是同一个数据子集。
- 新配置 `256*8` 在 3800 step 时累计约 **15.94B** 位置，但仍然是 `epoch 0`，说明一个 epoch 的位置数大于 15.94B。
- 一个很自洽的估计是：一个 epoch 约 **20B** 位置（10B 原始 token + 约 2x padding），那么：
  - 旧 18840 step = 约 **24.7%** 个 epoch；
  - 新 3800 step = 约 **79.7%** 个 epoch；
  - 新/旧累计 token ≈ `0.797 / 0.247 ≈ 3.23`，接近你说的 3~4 倍；
  - 新配置一个 epoch 约 `4768` step，按 `9.47s/step` 约 **12.5h**，和你估计的 13h 基本一致。
- 所以“token 多了 4 倍”不等于“数据集被完整看了 4 遍”。更准确地说：**旧 run 只看了第一个 epoch 的约 1/4，新 run 已经看了第一个 epoch 的约 4/5。**

## 2. 公式

每步序列数：

```text
seq_per_step = batch_per_rank * NPROC_PER_NODE * grad_accum
```

每步 token 位置数（含 padding）：

```text
tokens_per_step = seq_per_step * SEQ_LEN
```

累计看过的 token 位置：

```text
seen_tokens = steps * tokens_per_step
```

一个 epoch 的位置数由分组后的 sequence 数决定：

```text
epoch_positions = num_sequences * SEQ_LEN
steps_per_epoch = num_sequences / seq_per_step
```

注意：这里的 token 是**模型实际喂进去的位置数**，包含 padding，不等于原始文本 token 数。

## 3. 旧配置 / 新配置的 token 数

你给的两个场景：

- 旧：每卡 `16`，8 卡，`18840` step
- 新：每卡 `256`，8 卡，`3800` step

| 配置 | seq/step | tokens/step | steps | 累计 token |
|---|---:|---:|---:|---:|
| 旧 `16*8` | `128` | `262,144` | `18,840` | `4.94B` |
| 新 `256*8` | `2,048` | `4,194,304` | `3,800` | `15.94B` |

```text
旧累计 = 18840 * 262144  ≈ 4.94B
新累计 = 3800  * 4194304 ≈ 15.94B
新 / 旧 ≈ 3.23
```

如果新 run 最终跑 13h，按 `9.47s/step` 估算：

```text
13h / 9.47s ≈ 4,940 step
4,940 * 4,194,304 ≈ 20.7B token
20.7B / 4.94B ≈ 4.2x
```

这和你说的“token 是之前的 4 倍”基本一致。

## 4. 为什么旧版只看了约 5B

旧配置：

```text
18840 step * 16 * 8 * 2048
= 4.94B token 位置
```

如果数据集原始是 10B token，那么即使完全没有 padding：

```text
一个 epoch 的位置数 >= 10B
```

所以：

```text
4.94B / 10B < 50%
```

旧 run 最多只覆盖了不到一半的原始 token，更不用说 padding 后的位置数。因此旧 18840 step **不是完整一个 epoch**，或者旧 run 实际只用了约 5B 原始 token 的子集。

需要检查旧日志：

- 如果旧日志最后有 `saved epoch 0`，说明旧 run 确实跑完了一个 epoch；那旧 run 的数据集/`MAX_SAMPLES` 一定和新 run 不同。
- 如果旧日志只有 step，没有 `saved epoch 0`，说明旧 run 是中途停止，18840 不是 epoch 边界。
- 如果旧配置设置了 `STAGE1_MAX_STEPS_PER_LAYER=18840` 或类似值，那 18840 只是人为 step 预算，不是数据集一个 epoch。

## 5. 为什么同一个数据集会有更多 token

关键：**“数据集原始 token”和“一个 epoch 的 padded 位置数”不是同一个东西。**

### 5.1 每个文档被 padding 到 seq_len 的整数倍

`bottleneck_moe/data.py` 的 `_group_texts`：

```python
padded_length = ((length + seq_len - 1) // seq_len) * seq_len
```

一个长度为 `L` 的文档，会贡献：

```text
ceil(L / SEQ_LEN) * SEQ_LEN
```

个位置。

一个 epoch 的总位置数：

```text
epoch_positions = sum_i ceil(L_i / SEQ_LEN) * SEQ_LEN
```

如果文档短于 `SEQ_LEN`，每个文档会被补到完整 `SEQ_LEN`。

例如 `SEQ_LEN=2048`：

| 平均文档长度 | padding 倍率 | 原始 10B token 变成的位置数 |
|---:|---:|---:|
| 2048 | 1.00x | 10.0B |
| 1500 | 1.37x | 13.7B |
| 1200 | 1.71x | 17.1B |
| 1024 | 2.00x | 20.0B |
| 800 | 2.56x | 25.6B |
| 512 | 4.00x | 40.0B |

注意：要得到 2x 的 padding，并不需要平均长度小于 512；平均约 1024 就足够 2x。你看到的 3~4 倍 **不是 padding 倍率本身**，而是“padding 倍率 × 新旧 run 的 epoch 进度差”。

### 5.2 一个自洽的例子：一个 epoch ≈ 20B 位置

假设原始 10B token，padding 后一个 epoch 约 20B 位置：

```text
epoch_positions ≈ 20B
num_sequences ≈ 20B / 2048 ≈ 9.77M
```

旧 `16*8`：

```text
steps_per_epoch = 9.77M / 128 ≈ 76,294
旧 18840 step 的 epoch 进度 = 18840 / 76294 ≈ 24.7%
旧累计 = 0.247 * 20B ≈ 4.94B
```

新 `256*8`：

```text
steps_per_epoch = 9.77M / 2048 ≈ 4,768
新 3800 step 的 epoch 进度 = 3800 / 4768 ≈ 79.7%
新累计 = 0.797 * 20B ≈ 15.94B
```

所以：

```text
新 / 旧 = 0.797 / 0.247 ≈ 3.23
```

这完美解释了：

- 为什么旧只看了约 5B；
- 为什么新看了约 16B；
- 为什么新现在还是 `epoch 0`；
- 为什么新大概 13h 跑完：`4768 * 9.47s ≈ 12.5h`。

## 6. 从数据集角度：这些 token 是又被看了一遍吗？

分三种情况说清楚。

### 6.1 如果新 run 还在第一个 epoch

你现在 `epoch 0`，且 3800 step 还没结束：

```text
新累计 15.94B < epoch_positions
```

那么这些 token **不是第二个 epoch 又看了一遍**，而是：

- 新 run 在第一个 epoch 内继续往后扫；
- 旧 run 只扫了第一个 epoch 的前 1/4，新 run 扫到了 4/5；
- 多出来的部分主要是新 run 第一次看到的数据，不是重复看。

### 6.2 padding token 不是“重复阅读”

每个 batch 里都有 padding 位置：

```text
attention_mask = 0
labels = -100
```

这些位置会被模型前向计算，但：

- 不参与 attention；
- 不参与 LM loss / MSE loss；
- 不是“把同一段文本又读了一遍”。

它们只是让 batch 形状整齐、凑满 `SEQ_LEN` 的占位。它们会增加 `seen_tokens`，但不增加有效文本内容。

### 6.3 如果累计 token 超过了一个 epoch

如果：

```text
seen_tokens > epoch_positions
```

那么多出来的部分才是第二个/第三个 epoch，也就是同一批数据又被看了一遍。

当前如果 `epoch 0` 是准确的，说明还没有发生这种情况。

### 6.4 跨旧 run 和新 run

旧 run 和新 run 是两次独立实验：

- 新 run 会从数据集开头重新开始；
- 旧 run 看过的前 4.94B，新 run 可能也会看到；
- 这不是“同一个 run 内重复看”，而是两次独立训练都扫了同一个数据集的前半部分。

## 7. SwanLab 的 epoch 显示是否正常

代码里 stage1：

```text
scripts/train_stage1.py:371  print("step", global_step, "epoch", epoch, ...)
scripts/train_stage1.py:385  "epoch": epoch
scripts/train_stage1.py:393  tracker.log(payload, step=log_step)
```

stage2：

```text
scripts/train_stage2.py:215  print("epoch", epoch, "step", global_step, ...)
scripts/train_stage2.py:253  "epoch": epoch
scripts/train_stage2.py:255  step=log_step
```

结论：

- `epoch` 是 `for epoch in range(epochs)` 的整数索引。
- 第一个 pass 内它一直是 `0`，所以 SwanLab 里 epoch 曲线是一条 `0` 的水平线，**这是正常的**。
- 如果 `epochs=1`，它永远不会显示 `1`；跑完一个 epoch 后训练直接结束，所以 chart 最大值就是 `0`。
- 现在 3800 step 还在第一个 pass，显示 `epoch=0` 与“单 epoch 约 4768 step”是自洽的。

但有两个显示上的不足：

1. **没有小数 epoch 进度**  
   现在只记录整数 `epoch`，不会显示 `0.8`。如果想看进度，应记录：

   ```python
   "epoch": epoch,
   "epoch_progress": epoch + step_in_epoch / max(1, len(dataloader)),
   "global_step": global_step,
   ```

2. **SwanLab 横轴不是 global_step**  
   当前 `tracker.log(..., step=log_step)`，`log_step` 是“第几次记录”，不是训练 step。  
   例如 `log_every=10` 时，SwanLab 横轴 `0,1,2,...` 对应控制台 `0,10,20,...` step。  
   数值没错，但横轴语义不是真实 step。如果想对齐，可改成：

   ```python
   tracker.log(payload, step=global_step)
   ```

总结：**epoch 显示本身正常，flat 0 是第一个 epoch 未结束；但它只显示整数，且横轴不是 global step。** 若需要“epoch 进度 0.8”这种显示，需要额外加 `epoch_progress` 字段。

## 8. 如何核实当前 run

1. 看当前日志是否一直打印 `epoch 0`，以及是否已经出现 `saved epoch 0`。
2. 在训练初始化后打印：

   ```python
   print("dataset_len", len(dataloader.dataset))
   print("steps_per_epoch", len(dataloader))
   ```

   注意分布式下 `len(dataloader)` 是单 rank 的 step 数。

3. 检查当前环境变量：

   ```text
   DATASET
   DATASET_SPLIT
   TEXT_KEY
   SEQ_LEN
   MAX_SAMPLES
   DATA_MODE
   STAGE1_MAX_STEPS_PER_LAYER
   ```

4. 如果旧 run 的日志里有 `saved epoch 0`，说明旧 run 跑完了一个 epoch。若旧 run 的 `DATASET/SEQ_LEN/MAX_SAMPLES` 也完全一致，那么旧 run 的 `tokens_per_step` 必然不是简单的 `16*8*2048`，否则旧 epoch 只有 4.94B 和新 epoch 对不上；重点查旧 run 的 `STAGE1_GRAD_ACCUM` 和旧代码版本。
5. 如果旧日志没有 `saved epoch 0`，说明旧 run 只是中途停了，18840 不是 epoch 边界。
6. 如果想固定旧 run 的 token 预算，用：

   ```bash
   STAGE1_MAX_STEPS_PER_LAYER=1178 ...
   ```

   如果是 `256*8`，1178 step 约等于旧的 4.94B token。

## 9. 新增的数据统计输出（代码位置）

数据处理完成的位置在 `build_lm_dataloader()` 之后。

stage1：

```text
scripts/train_stage1.py:143   build_lm_dataloader(...)
scripts/train_stage1.py:162   dataloader_stats(...)
scripts/train_stage1.py:178   print("[stage1][data] ...")
```

stage2：

```text
scripts/train_stage2.py:87    build_lm_dataloader(...)
scripts/train_stage2.py:106   dataloader_stats(...)
scripts/train_stage2.py:122   print("[stage2][data] ...")
```

公共函数：

```text
bottleneck_moe/data.py:277    dataloader_stats(...)
bottleneck_moe/data.py:322    count_non_padding_tokens(...)
```

启动后会打印类似：

```text
[stage1][data] dataset_sequences=... dataset_tokens=... non_padding_tokens=... padding_tokens=... batches_per_epoch=... optimizer_steps_per_epoch=... tokens_per_step=... tokens_per_epoch=...
[stage1][data] planned_optimizer_steps=... planned_tokens=...
```

字段含义：

| 字段 | 含义 |
|---|---|
| `dataset_sequences` | 分组、padding 后，全局 sequence 数 |
| `dataset_tokens` | `dataset_sequences * seq_len`，含 padding 的总位置数 |
| `non_padding_tokens` | `attention_mask` 求和，真实 token 数，不含 padding |
| `padding_tokens` | `dataset_tokens - non_padding_tokens`，纯 padding 位置数 |
| `batches_per_epoch` | 单 rank 每 epoch 的 batch 数 |
| `optimizer_steps_per_epoch` | 单 rank 每 epoch 的 optimizer step 数（考虑 grad_accum） |
| `tokens_per_step` | 一次 optimizer step，全局 token 位置数 |
| `tokens_per_epoch` | 实际参与一个 epoch 的全局 token 位置数 |
| `planned_tokens` | 按 `epochs` / `max_steps` 计划总共会吃的 token 位置数 |

当前已经吃掉的 token：

```text
seen_tokens = current_global_step * tokens_per_step
```

如果当前是 `256*8`、`grad_accum=1`、`seq_len=2048`：

```text
tokens_per_step = 256 * 8 * 1 * 2048 = 4,194,304
3800 step 已经吃 ≈ 15.94B token 位置
```

如果到 13h 约 4940 step：

```text
4940 * 4,194,304 ≈ 20.7B token 位置
```

注意：

- 这是 **stage1 的 token**；如果要算模型从 prepare + stage1 + stage2 的总量，需要把各阶段日志里的 `tokens_per_epoch` / `tokens/seen` 相加。
- `STAGE1_FIT_BLOCK=1` 时的 block projection 拟合、`quick_eval`、`lm_eval` 不计入上面的训练 token。
- `DATA_MODE=streaming` 时 `dataset_sequences` 和 `batches_per_epoch` 可能是 `-1`，无法预先算 epoch 总量，只能用 `max_steps` 或实际 step 计数。
- SwanLab 新增了 `tokens/seen`、`tokens/epoch` 和 `epoch_progress`，可以直接看当前累计 token 和 epoch 进度。

---

3. 两个方案对比
方案	padded token	epoch steps	估算时间	context	代码复杂度	主要风险
当前 per-doc pad 2048	23.13B	5515	14.3h	2048	无	57% padding 浪费
EOS+packing，普通 causal	~9.90B	~2360	~6.1h	2048	低	cross-doc attention
EOS+packing + block mask	~9.90B	~2360	~6–7h	2048	中/高	Stage2 teacher 需改
seq_len=1024	~10–12B	~5.5–6.5k	~7–8h	1024	低	长文档丢上下文
seq_len=512	~10–11B	~10–12k	~6.5–8h	512	低	context 太短