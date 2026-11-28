# Bottlenecked Fine-Grained MoE：Dense Transformer 压缩与蒸馏方案

> 版本：v1.0（2026-11-28）  
> 核心思路：**静态 Attention Group Pruning + 窄维 Fine-Grained Top-k MoE FFN + 层末 `d→D` 投影 + Layer-wise KD**。

## 1. 研究目标

从一个预训练 Dense Decoder-only Transformer 构造压缩 Student：通过裁剪 Attention 的完整 Head/KV 组，把 Attention 输出宽度降到 `d`；在 `d` 维空间执行细粒度 Top-k MoE FFN；最后用 `d→D` 投影恢复原始残差流维度。Teacher 冻结，以逐层重建蒸馏和端到端蒸馏训练 Student。

与 DivMoE 的区别：DivMoE 先训练多个领域 Dense 分支，再跨领域组合专家；本方案直接从单个 Dense Teacher 中压缩 Attention 和 FFN，不额外训练领域 Teacher。

## 2. 主架构

### 2.1 维度定义与 Attention 压缩

记：

- `D`：Transformer residual hidden size，层间输入输出维度。
- `Hq`：Query Head 数量；`Hkv`：KV Head 数量。
- `dh`：单个 Head 的维度。
- `r = Hq / Hkv`：每个 KV Head 对应的 Query Head 数（GQA 分组大小）。
- `K`：每层保留的完整 GQA 组数。
- `d = K × r × dh`：压缩后的 Attention 输出宽度，也是 Student FFN 的输入/输出宽度。

**主方案选择：按 GQA 组做静态剪枝，不在推理时对所有 Head 做软加权。** 一个 GQA 组包含一个 KV Head 及其对应的 `r` 个 Query Heads。校准后，每层保留 `K` 个组，并同步裁剪这些组对应的 Q/K/V 投影参数。这样既保持 GQA 映射合法，也实际减少 QKV 投影、QK/AV 计算和 KV Cache。

保留后的 Head 输出直接拼接：

\[
A_l=\operatorname{Concat}(O_{h_1},\ldots,O_{h_{Kr}})
\in\mathbb R^{B\times T\times d},\qquad d=Kr d_h.
\]

其中 `O_h` 是每个 Query Head 完成注意力计算后的输出。没有额外的可学习 `D→d` 下投影；`d` 由保留的 Head 数和 `dh` 直接确定。

GQA 下同时保留完整的 Query/KV 组：

\[
H_q'=Kr,\qquad H_{kv}'=K.
\]

对于 MHA，`r=1`，因此 `d=Kdh`。第一版使用每层固定的 Head 组，不做 Token-wise 动态 Head Routing，以保持静态张量形状和高效 Kernel 执行。

### 2.2 窄维 MoE FFN

Student 的 SwiGLU FFN 在 `d` 维空间运行。为最大程度复用 Teacher 的 FFN 中间通道，第一版保留 Teacher 的中间宽度 `F`，再将其均匀切分成 `N` 个互不重叠的专家；每个专家宽度为 `F/N`，每个 Token 激活 `k` 个专家。

令压缩 FFN 输入为 `x∈R^d`，专家 `i` 对应通道集合 `I_i`：

\[
E_i(x)=W_{down}[:,I_i]\left[\operatorname{SiLU}(W_{gate}[I_i,:]x)\odot W_{up}[I_i,:]x\right].
\]

路由与输出：

\[
r(x)=xW_r,\quad \mathcal S(x)=\operatorname{TopK}(r(x),k),
\]

\[
\operatorname{MoEFFN}(x)=\sum_{i\in\mathcal S(x)}g_i(x)E_i(x),
\]

其中 `g_i` 为 Top-k 专家上的 Softmax 权重，并加入 Load Balancing Loss（必要时加 Router Z-loss）。所有专家全激活并求和时，可以精确重建**压缩版 Dense FFN**；Top-k 激活则用来减少实际 FFN 计算。

### 2.3 融合式 Bottleneck Block 与残差

主方案采用一个外部 `D` 维残差连接；Attention 和 FFN 的主要计算都在 `d` 维完成：

\[
A_l=\operatorname{HeadPrunedAttention}(\operatorname{Norm}_D(X_l)),
\]

\[
B_l=A_l+\operatorname{MoEFFN}_l(\operatorname{Norm}_d(A_l)),
\]

\[
\boxed{X_{l+1}=X_l+B_lW_{block,l}},\qquad W_{block,l}\in\mathbb R^{d\times D}.
\]

张量形状：`X_l:[B,T,D]`，`A_l/B_l:[B,T,d]`，`W_block:[d,D]`，`X_{l+1}:[B,T,D]`。

这是一个**融合式 Block**：Student 不再在 FFN 前使用原始 `o_proj:D_attn→D`，而由层末 `W_block:d→D` 将整个窄维 Block 的更新映射回残差流。由于线性投影跨过了非线性 FFN，不能声称它与原始 `o_proj` 移位代数等价；`W_block` 通过逐层重建蒸馏学习 Teacher 的完整 Block 更新。

## 3. 参数转换与初始化

### 3.1 Attention 组选择

1. 在校准语料上运行 Teacher，记录每层各 GQA 组的输出。
2. 逐层闭环处理：第 `l` 层的校准输入使用已经转换的 Student 上游输出。
3. 根据组输出的 Gram / 重建误差评价候选组组合，选择保留的 `K` 个完整组；例如 8 组选 2 组时共有 28 种组合。
4. 导出时按组裁剪 `q_proj/k_proj/v_proj` 对应权重，并同步更新 `num_attention_heads`、`num_key_value_heads`、GQA 映射和 KV Cache 形状。

这个步骤沿用《MoE探索》旧方案的“逐层闭环选组”思想；但当前融合式 Block 的输出矩阵是 `W_block`，不再把原始 `o_proj` 当作 Student 中 FFN 前的 `D_attn→D` 投影。

### 3.2 FFN 权重压缩与专家切分

Teacher 的 FFN 输入宽度是 `D`，Student FFN 输入宽度是 `d`，不能直接把 Teacher 的 `gate_proj/up_proj` 原样切片。使用校准激活做离线权重压缩：

- 记 Student 选中 Head 拼接结果为 `A_l:[n,d]`，Teacher 原 FFN 的输入（原 Attention 残差之后）为 `H^T_{ffn,l}:[n,D]`。
- 用 Ridge Regression 拟合离线映射 `R_l:[d,D]`，使 `A_l R_l≈H^T_{ffn,l}`。
- 将 `R_l` 吸收到 Teacher 的 `gate_proj/up_proj` 权重中，得到 Student 的 `[F,d]` 权重；`R_l` 不作为 Student 推理时的额外投影层。
- 对 Teacher `down_proj` 的输出做低秩 / PCA 子空间压缩，得到 Student 的 `[F,d]` down projection；再通过层末 `W_block:[d,D]` 恢复完整层输出。
- 完成上述压缩后，再按中间通道索引将 `F` 个通道均匀切成 `N` 个专家。

### 3.3 层末输出投影

对每层 Student 瓶颈特征 `B_l:[n,d]` 与 Teacher 的 Block 更新目标 `ΔH_l^T:[n,D]`，用校准数据拟合：

\[
W_{block,l}=\arg\min_W\|B_lW-\Delta H_l^T\|_F^2+\lambda\|W\|_F^2.
\]

其中 `ΔH_l^T` 是 Teacher 对应层的输出相对输入的更新量。该初始化将 Teacher 的 Attention 输出混合、FFN 输出映射及层内重建误差统一交给 `W_block` 拟合；随后与 FFN、Router 一起训练。

## 4. 训练方法

Teacher 全程冻结，Student 按以下两阶段训练。

### Stage 1：逐层闭环重建蒸馏

- 缓存 Teacher 各层输入/输出及 FFN 输入激活。
- 从第 0 层开始，逐层构造 Student；当前层输入使用已转换 Student 上游的输出，目标使用 Teacher 对应层输出。
- 先用校准数据初始化 `R_l`、压缩 FFN 权重和 `W_block`，再训练该层专家与 Router。
- 基础损失：

\[
\mathcal L_{layer}^{(l)}=\operatorname{MSE}(H_{l+1}^{S},H_{l+1}^{T}).
\]

### Stage 2：端到端知识蒸馏

将完整 Student 串联，用同一批 Token 分别运行 Teacher 和 Student：

\[
\mathcal L=\mathcal L_{LM}+\alpha\mathcal L_{logitKD}
+\beta\sum_l\lambda_l\mathcal L_{hidden}^{(l)}
+\gamma\mathcal L_{balance}+\eta\mathcal L_{z}.
\]

- `L_LM`：Student Next-Token Prediction Cross-Entropy。
- `L_logitKD`：Teacher/Student 最终词表分布 KL。
- `L_hidden`：对齐每层恢复到 `D` 后的 Hidden States。
- `L_balance`：避免 Router 负载集中。
- `L_z`：可选 Router Z-loss。

初版不强制做逐 Head Attention Map KD，因为 Teacher 与 Student 的 Head 数及分组已经不同；以层输出和 Logits 蒸馏为主。

## 5. 实验阶段

### Phase 1：验证两个压缩组件及其组合

| 模型 | Attention | FFN | 目的 |
|---|---|---|---|
| Teacher | 原始 Dense | 原始 Dense | 能力上界 |
| S1 | GQA 组剪枝 | 窄维 Dense FFN（全激活） | 验证 Attention 窄化与层末恢复 |
| S2 | 原始 Attention | Top-k MoE FFN | 验证 FFN 专家化 |
| S3 | GQA 组剪枝 | Top-k MoE FFN | 完整方案 |

### Phase 2：关键消融

| 消融项 | 主方案 | 对照方案 | 观察重点 |
|---|---|---|---|
| Head 压缩 | 静态保留 K 个完整 GQA 组 | 组内多个 Head 输出 Softmax 加权后合并 | 重建质量；注意后者仍需计算组内所有 Head，通常不减少主要 Attention FLOPs |
| `o_proj` | 移除原 `o_proj`，层末 `W_block:d→D` 重建整个 Block 更新 | 在 FFN 前增加窄版 `o_proj^b:d→d`，层末仍保留 `W_block` | 是否值得增加一次窄维投影以改善 Head 混合 |
| Expert 数 / 激活数 | `N=8,k=2` | `N∈{4,16}`、`k∈{1,4}` | NLL、专家利用率、实际 FLOPs |
| 专家划分 | Uniform Split | Activation / Co-activation Clustering | Dense 重建误差及稀疏路由性能 |
| 训练目标 | Layer-wise → End-to-End KD | 直接 End-to-End KD | 收敛、层误差累积与最终能力 |

### Phase 3：压缩率搜索

- 保留 GQA 组比例：`K/Hkv ∈ {0.75, 0.5, 0.25}`（按可整除的组数取值）。
- FFN：先固定 `N=8,k=2` 验证结构，再搜索专家数和激活数。
- 每层可先使用统一 `K`；只有统一宽度结果稳定后，再研究 layer-wise 分配。

### Phase 4：效果与效率评测

- **语言建模：** FineWeb-Edu / FineMath 的 NLL、PPL。
- **模型能力：** 选择少量知识、常识、数学与代码基准。
- **结构指标：** Total Parameters、Active Parameters、每层 Head/Expert 利用率、Hidden Reconstruction MSE、Logits KL。
- **效率指标：** 分项 Attention/FFN/LM Head FLOPs、Prefill/Decode Throughput、Token Latency、Peak Memory、KV Cache。

必须实测真实稀疏 Kernel 的吞吐与延迟；加权合并但仍执行全部 Head 的版本不能宣称节省了主要 Attention 计算。

## 6. 最相关论文与代码（精选）

### Attention 结构化压缩

**Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning**（ICLR 2024）  
论文：https://arxiv.org/abs/2310.06694  
代码：https://github.com/princeton-nlp/LLM-Shearing  
参考：从预训练 LLM 中结构化裁剪 Attention Heads、FFN intermediate dimensions、hidden dimensions；重点看 Head 权重裁剪、模型结构导出和压缩后训练。

**GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints**（EMNLP 2023）  
论文：https://arxiv.org/abs/2305.13245  
参考：理解 Query/KV Head 分组、KV 权重复用与 GQA checkpoint 转换；本方案选择完整 GQA 组，避免破坏 Query-to-KV 映射。

### FFN 专家构造

**MoEfication: Transformer Feed-forward Layers are Mixtures of Experts**（Findings of ACL 2022）  
论文：https://arxiv.org/abs/2110.01786  
代码：https://github.com/thunlp/moefication  
参考：Dense FFN 中间神经元分组、Balanced K-means、Co-activation Graph 和 Router 训练。官方仓库包含专家构造示例，但依赖较旧，适合借鉴算法，不建议直接作为 Qwen3 训练框架。

### 瓶颈结构与逐层蒸馏

**MobileBERT: A Compact Task-Agnostic BERT for Resource-Limited Devices**（ACL 2020）  
论文：https://arxiv.org/abs/2004.02984  
代码：https://github.com/google-research/google-research/tree/master/mobilebert  
参考：Block 内瓶颈表示、逐层 Feature Map Transfer 和 Attention Transfer。其瓶颈由投影矩阵实现；本方案改为通过 Attention Head 组剪枝直接形成窄表示。

**FineRMoE: Dimension Expansion for Finer-Grained Expert with Its Upcycling Approach**（2026）  
论文：https://arxiv.org/abs/2603.13364  
代码：https://github.com/liaoning97/FineRMoE  
参考：细粒度专家扩展到输出维度、双层稀疏计算及 Upcycling 实现；作为后续扩展参考，不是本方案的直接复现。

## 7. 第一版实现顺序

1. 选定一个 Dense GQA Teacher，确认 `Hq/Hkv/dh/D/F`，实现按完整 GQA 组裁剪 Q/K/V，并验证输出形状和 KV Cache。
2. 用校准集逐层选择 K 个 Head 组，形成 `d=K×(Hq/Hkv)×dh`。
3. 用校准激活将 Teacher FFN 压缩到 `d` 输入/输出，切分成 `N` 个互斥专家，先验证全专家求和的窄维 Dense FFN。
4. 加入 Top-k Router 和负载均衡；拟合每层 `W_block:d→D`。
5. 逐层闭环重建蒸馏，再进行端到端 LM + KD。
6. 完成 S1/S2/S3 对照、Head 加权聚合消融和实际推理性能测试。

**首轮主结果要回答的问题：** 在匹配每 Token FLOPs 的条件下，Attention 组剪枝与窄维 Top-k MoE FFN 的组合，是否比单独压缩 Attention 或单独稀疏化 FFN 更好地保留 Dense Teacher 的语言建模能力？
