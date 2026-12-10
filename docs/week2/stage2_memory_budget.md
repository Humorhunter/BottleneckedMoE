# Stage2 显存与 batch 上限核算

本文按当前代码和实际模型配置，解释 Stage2 为什么 batch 只能开得比较小，以及显存到底被什么占掉。

结论先说：

- Stage2 的瓶颈不是 teacher/student 权重，而是 **B×T×vocab 的 logits 以及 KL 的 full-vocab float 临时量**。
- 在当前 `T=1024`、`B=8` 下，仅 teacher/student logits + KL 相关张量就可能占 **20–35 GiB**。
- DeepSpeed ZeRO-2 只省 student 的梯度/optimizer，约 **5 GiB**，对 logits/KL 基本没有帮助。
- `B=8` 是 80GB 卡上的保守安全点；`B=16` 已经在 70–95 GiB 区间，容易受碎片和临时量影响而 OOM；`B=32` 基本不可能。
- 如果 `T=2048`，logits/KL 再翻倍，`B=8` 本身就已经接近上限。

## 1. 核算条件

当前 Stage2 关键配置：

```text
seq_len T = 1024
micro batch per GPU B = 8
world_size = 8
vocab_size V = 151936
teacher = Qwen3-0.6B-Base, bf16
student = BottleneckMoE, 当前加载为 fp32
DeepSpeed ZeRO-2, bf16
```

1 GiB = 1024^3 bytes，下文的 GiB 都按这个换算。

## 2. 参数存储：teacher 和 student 各自多大

### 2.1 Teacher

实际 `model.safetensors` 参数量：

```text
teacher params = 596,049,920
bf16 = 596,049,920 × 2 bytes = 1.11 GiB
fp32 = 2.22 GiB
```

Teacher 在 Stage2 中是冻结的：

- 没有梯度；
- 没有 optimizer state；
- 但 teacher 的 logits 和 hidden states 仍然会保留在显存里。

### 2.2 Student

实际 `student.pt` 参数量：

```text
student params = 487,491,584
fp32 = 487,491,584 × 4 bytes = 1.82 GiB
bf16 = 0.91 GiB
```

Student 参数构成：

| 部分 | 参数量 | fp32 | 说明 |
|---|---:|---:|---|
| `embed_tokens` | 155,582,464 | 0.58 GiB | 词嵌入 |
| `lm_head` | 155,582,464 | 0.58 GiB | 当前没有真正 tie |
| 28 层 Transformer/MoE | 176,325,632 | 0.66 GiB | 每层约 6.30M |
| 最终 norm | 1,024 | 忽略 | |

注意：student 配置里虽然写着 `tie_word_embeddings=True`，但当前 `BottleneckMoEForCausalLM` 仍然创建了独立的 `lm_head`，实际 `student.pt` 里 `embed_tokens` 和 `lm_head` 各存了一份。因此：

```text
embed + lm_head = 311,164,928 params
```

约占 student 总参数量的：

```text
311,164,928 / 487,491,584 ≈ 63.8%
```

Student 完整训练状态（无 DeepSpeed）：

```text
权重       1.82 GiB
梯度       1.82 GiB
AdamW m/v  2 × 1.82 = 3.63 GiB
合计       7.27 GiB / GPU
```

DeepSpeed ZeRO-2 分片梯度和 optimizer 后：

```text
权重 1.82 + (梯度 1.82 + AdamW 3.63) / 8
= 1.82 + 0.68
≈ 2.50 GiB / GPU
```

如果 DeepSpeed 把模型权重也转成 bf16，并保留 fp32 master，实际大约在 **1.6–2.6 GiB/GPU** 之间。

## 3. 单个 batch 的 logits 有多大

Logits 张量大小：

```text
B × T × V
```

当前 `B=8, T=1024, V=151936`：

```text
8 × 1024 × 151936 = 1,244,659,712 elements
```

单份大小：

```text
bf16: 1,244,659,712 × 2 / 1024^3 = 2.32 GiB
fp32: 1,244,659,712 × 4 / 1024^3 = 4.64 GiB
```

以下为 chunked KL 之前的 full-vocab 预算；改造后 KL 临时量会显著下降。

Stage2 中同时存在多份：

| 张量 | 位置 | 大小 |
|---|---|---:|
| `teacher_outputs.logits` | teacher 原始 bf16 | 2.32 GiB |
| `teacher_logits` | `.float()` 后 | 4.64 GiB |
| `student_outputs["logits"]` | student 原始 bf16 | 2.32 GiB |
| `student_logits` | `.float()` 后 | 4.64 GiB |
| **合计** |  | **13.9 GiB** |

也就是说，还没算 KL 内部 softmax/log_softmax，teacher/student 的 logits 已经有约 **13.9 GiB**。

如果 `B` 翻倍到 16，这一项翻倍到 **27.8 GiB**；`B=32` 则是 **55.7 GiB**。

## 4. KL 本身还要多少临时量

`masked_kl_div` 原始实现是 full-vocab 计算：

```python
student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
teacher_probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
```

现已改为按 token 行分块的 `chunked KL`：每次只把 `C` 行 logits cast 到 fp32，并在自定义 autograd backward 中分块重算 `student_probs - teacher_probs`。默认 `C=256`，可用 `STAGE2_KL_CHUNK_TOKENS` 调整。这样不会再产生 full `[B,T,V]` 的 fp32 logits/概率/KL 临时量；KL 分母也改为有效 token 数，即 per-token 平均。

最低限度需要：

```text
student_log_probs: 4.64 GiB
teacher_probs:     4.64 GiB
```

仅这两项就是 **9.27 GiB**。

实际还会出现：

- `logits / temperature` 的除法临时量；
- `kl_div` 内部的 full-vocab 临时量；
- 可能的 contiguous/cast 临时量。

所以 KL 相关峰值通常在“最低 9.27 GiB”基础上再多 **5–14 GiB**，合计约 **14–23 GiB**，具体取决于 PyTorch 算子融合和 allocator。

## 5. Hidden states 和 student 激活

当前代码用了：

```python
teacher(... output_hidden_states=True)
student(... output_hidden_states=True)
```

每个 hidden state 大小：

```text
B × T × H = 8 × 1024 × 1024 = 8,388,608 elements
bf16 = 16 MiB
```

29 个 hidden states：

```text
29 × 16 MiB ≈ 0.45 GiB
```

Teacher 和 student 各一份，约 **0.9 GiB**。这部分不是主要瓶颈。

Student 反向传播还需要保存每层 attention/MoE 的中间激活。按当前结构粗估，`B=8, T=1024` 下大约 **3–6 GiB**；具体取决于 SDPA 实现、MoE top-2 的 token 数和 autograd 保存策略。

Teacher 因为 `no_grad`，不保存反向图，只保留 forward 输出，所以 teacher 的激活不是主要问题。

## 6. B=8 的显存预算

按 `T=1024, B=8, ZeRO-2` 粗估：

| 项目 | 估算 |
|---|---:|
| Teacher 权重 bf16 | 1.1 GiB |
| Student 权重 + 梯度/optimizer（ZeRO-2） | 2.5 GiB |
| Teacher hidden states | 0.45 GiB |
| Student hidden states | 0.45 GiB |
| Teacher/student logits（bf16 + float 各一份） | 13.9 GiB |
| KL log_softmax/softmax/临时量 | 9–23 GiB |
| Student 中间激活 | 3–6 GiB |
| LM cross-entropy / contiguous / DDP / allocator 余量 | 3–8 GiB |
| **合计** | **约 34–56 GiB** |

这解释了为什么 `B=8` 能跑，但已经用掉相当一部分 80GB。

如果 `B=16`，logits 和 KL 这两块基本翻倍：

```text
B=16 仅 logits + KL 最低值 ≈ 46 GiB
加上激活/权重/临时量，约 70–95 GiB
```

因此 `B=16` 是“可能能跑，但很容易 OOM”的区间。`B=32` 仅 logits + KL 就超过 90 GiB，肯定不行。

## 7. 为什么不是 ZeRO-2 的锅

ZeRO-2 主要分片：

- student 梯度；
- student AdamW optimizer state。

它只节省约：

```text
完整 student 训练状态 7.27 GiB
- ZeRO-2 后约 2.50 GiB
≈ 4.8 GiB
```

而 logits/KL 是 **20–35 GiB** 级别。DeepSpeed 省下来的 5 GiB 不足以把 batch 从 8 翻到 16，更不可能翻到 32。

Teacher 权重只有 1.1 GiB，也不值得为了它上 ZeRO-3 或复杂分片。

## 8. 为什么 T=2048 时 B=8 就已经接近上限

当 `T=2048` 时，logits 和 KL 全部随 T 线性翻倍：

```text
B=8, T=2048 仅 logits + KL 最低值 ≈ 46 GiB
加上激活、权重、临时量后约 60–85 GiB
```

所以如果旧配置是 `seq_len=2048`，`B=8` 基本就是上限；`B=16` 会直接 OOM。

如果当前 `seq_len=1024`，`B=16` 值得实测；`B=8` 是保守安全值，但未必是绝对物理上限。

## 9. 优化优先级

### 9.1 已实现：chunked KL（收益最大）

不再一次性构造 full `[B,T,V]` 的 float logits、softmax 和 KL 临时量，而是按 token 行分块：

```text
每次只处理 C 行 token
C=256 时，单份 float [C,V] ≈ 0.145 GiB
```

这会把 KL 分块临时量从 9–23 GiB 降到 1 GiB 以下，同时避免 full float logits；student logits 本身及其 bf16 梯度仍然存在。实现位于 `bottleneck_moe/losses.py`，通过自定义 autograd 在 backward 中分块重算梯度，避免 autograd 保留所有分块的中间 softmax。

- 默认 `STAGE2_KL_CHUNK_TOKENS=256`；
- Stage2 与 batch probe 共用同一实现；
- 目标函数不变，仍是完整 vocab 的 KL；
- 分母使用 `attention_mask.sum()`，避免 KL 随序列长度放大。

### 9.2 第二优先：chunked logits / 避免 full-vocab logits

更进一步，不让 teacher/student 一次生成完整 `[B,T,V]` logits：

- teacher 只取 final hidden，分块过 `lm_head`；
- student 的 LM loss 和 KL 也分块算；
- 不再保留 teacher/student 两份 full logits。

这样可以同时消掉：

- 13.9 GiB 的 bf16/float logits；
- LM cross-entropy 的 log_softmax 临时量；
- KL 的 full-vocab 临时量。

这是最彻底的优化，但实现难度最高，需要改 student forward 或增加 chunked head。

### 9.3 第三优先：去掉不必要的 `.float()` 和除法临时量

如果暂时不做 chunking，可以：

- 不在全量 logits 上 `.float()`；
- `temperature == 1.0` 时跳过除法；
- 只对当前 KL 计算块做 fp32 cast；
- 避免 teacher/student 原始 bf16 logits 和 float logits 长时间同时存在。

这属于中等改动，能省几 GiB。

### 9.4 第四优先：tie student 的 `lm_head`

Student 当前 `embed_tokens` 和 `lm_head` 各 155.58M 参数，实际没有 tie。

如果让 `lm_head.weight` 与 `embed_tokens.weight` 共享：

- 少 155.58M 参数；
- 权重省 0.58 GiB fp32；
- 完整 DDP 训练状态省约 2.3 GiB；
- ZeRO-2 下每卡约省 0.8 GiB。

这个改动简单，且 teacher 本身也是 tied embedding，语义上合理；需要确认 student 的 embed 和 lm_head 初始化是否本来就来自同一个 teacher 权重。

### 9.5 第五优先：gradient accumulation

不改显存峰值，用累积梯度换更大的有效 batch：

```text
micro batch B=8
grad_accum=4
effective batch=32
```

代价是同样 token 数下 step 更慢，但不需要把 B 真开到 32。

当前 Stage2 还没有真正的 grad accumulation 逻辑，需要同时改 dataloader、loss scaling、optimizer step 和 DeepSpeed 配置。

### 9.6 其他优化

| 方案 | 预计收益 | 代价 |
|---|---:|---|
| student activation checkpointing | 省 2–5 GiB | 慢 20–30% |
| seq_len 1024 → 512 | logits/KL 减半 | 改变训练上下文 |
| teacher CPU offload | 省 1.1 GiB | teacher forward 变慢 |
| 8-bit Adam / optimizer offload | 省 1–2 GiB | 额外依赖/速度损失 |
| ZeRO-3 / teacher 分片 | 收益很小 | 复杂，不建议 |

## 10. 实际建议

1. 先看 Stage2 日志里的 `peak_mem_gb`，再对比 `nvidia-smi` 的 reserved memory。
2. 如果当前是 `T=1024, B=8`，可以先试一次 `B=16`；如果 OOM，不要继续加 batch，直接做 chunked KL。
3. 如果当前是 `T=2048`，`B=8` 已经接近上限，优先 chunked KL，不要先试 `B=16`。
4. 想在不改显存的情况下提高有效 batch，先用 gradient accumulation。
5. 最容易落地且无精度风险的两项是：**tie lm_head** 和 **chunked KL**。
