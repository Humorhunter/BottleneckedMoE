搭建代码

Bottlenecked_MoE_实验方案

训练发现：

1. layer2之后梯度爆炸 --> 修正 \(W_{\text{block}}\) 的 target

---

我们应该选用close-loop还是open-loop

---

2. GPU Mem 没打满 --> batch_size x4，提高吞吐

新问题：怎么选 lr

总数据量不变，batch x4，lr 不变 --> 每层末的 loss 要更高，质量更差（经典做法是线性增加 lr）

但是后面的layer又振荡明显 --> 设置 per-layer LR --> 脚本 smoke_test 枚举选出每层最合适的 LR

---

2 layers 需要 5:20:00 --> stage1 72h 太久

解决方案：

1. attention 8->2 太过激进

    - 实验现象：

    a. 解析 prepare 阶段的 group_error 具体含义
        目前 layer0/1 都是 1e8 量级；但是 layer2 开始突然跳到 1e11 量级
        然后 layer2-18都稳定在 1e11 左右，layer15-26开始逐渐加速增加，在layer26到达 5e11 顶峰，然后 layer27 跌回 5e10.

        在 collect_closed_loop_layer_stats 中：
        - Prefix 来自 Student 已经转换的前缀层。
        - Teacher Next 来自 Teacher 自己的完整前向。
        - Block Target 是 Teacher Next 减去 Student Prefix。
        即：
        \[
        t_l=X_{l+1}^T-X_l^S
        \]
        文件还指出，layer0、layer1 的 Student Prefix 与 Teacher Prefix 非常接近，layer1 的重建 loss 小于 0.1，因此 layer2 的异常不能简单归因于前两层误差积累。

        最可能的原因是：

        Teacher 在早期 layer2 出现了激活尺度突变（Massive Activations）。

        也就是某些 Hidden Dimension 的数值突然变大，导致：
        \[
        \|X_3^T-X_2^S\|_2^2
        \]
        也随之增大。

    - 改进思路参考：

    a. 动态选择 Head：不必每个 Token 都使用所有 Heads

    MoH: Multi-Head Attention as Mixture-of-Head Attention — ICML 2025

    https://github.com/SkyworkAI/MoH

        把 Attention Heads 直接看成 MoE 中的 Experts，Router 为每个 Token 选择 Top-K Heads

        重要的设计：Shared Heads + Routed Heads。
        - Shared Heads：始终激活，捕获不同上下文之间的通用信息。
        - Routed Heads：由 Router 动态选取，负责更具输入依赖性的计算。
        这样不会把所有 Head 一视同仁地删掉，而是保留通用能力，同时动态分配计算量。

        论文在 ViT、DiT 和 LLM 上进行了实验，使用 50%–90% 的 Heads；在 LLaMA3-8B 上使用 75% 的激活 Heads，14 个 Benchmark 的平均成绩报告为 64.0%，比其比较的原始 LLaMA3-8B 高 2.4 个百分点。

    b. Procrustes Head Alignment + Merge

    Align Attention Heads Before Merging Them: An Effective Way for Converting MHA to GQA — Findings of EMNLP 2025
    
    https://github.com/fpcsong/mha2gqa

        1. 根据 KV Cache 的相似性，对 Attention Heads 分组。
        2. 使用 Generalized Procrustes Analysis，对组内 Heads 做正交变换对齐。
        3. 在尽可能保持模型计算不变的前提下，让同组 Heads 更相似。
        4. 使用 \(L_0\) 正则化进一步压缩冗余 KV 参数。
        5. 将模型转化为标准 GQA 结构。
        实验中，LLaMA2-7B 的 KV Heads 压缩比例最高达到 87.5%，Sheared-LLaMA-1.3B 达到 75%，并报告了可接受的性能下降。