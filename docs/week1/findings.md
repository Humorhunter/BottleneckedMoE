bash scripts/run_stage1.sh
bash scripts/run_stage2.sh
bash scripts/run_quick_eval.sh
bash scripts/run_lm_eval.sh

---

bash scripts/run_lr_range.sh 

搭建代码

训练发现：

1. layer2之后梯度爆炸 --> 修正 \(W_{\text{block}}\) 的 target

2. GPU Mem 没打满 --> batch_size x4，提高吞吐

新问题：怎么选 lr

总数据量不变，batch x4，lr 不变 --> 每层末的 loss 要更高，质量更差（经典做法是线性增加 lr）

但是后面的layer又振荡明显 --> 设置 per-layer LR --> 脚本 smoke_test 枚举选出每层最合适的 LR

---

0. 数据与计算原理：每个 layer 保留上一层的什么输出？GPU 主要存什么？一个stage1总数据加载过几次

1. 依旧爆炸 --> prepare 阶段重跑 --> group_error !!

2. 存在累积 GPU Mem Use，潜在的 OOM 风险，修复

3. 2 layers 需要 5:20:00 --> stage1 72h 太久！--> 有没有 deepspeed / flashattn

解决方案：

1. attention 8->2 太过激进

    - 实验现象：

    a. 解析 prepare 阶段的 group_error 具体含义
        目前 layer0/1 都是 1e8 量级；但是 layer2 开始突然跳到 1e11 量级
        然后 layer2-18都稳定在 1e11 左右，layer15-26开始逐渐加速增加，在layer26到达 5e11 顶峰，然后 layer27 跌回 5e10.

        我感觉这和每层的表达能力直接挂钩，这也解释了为什么 layer2 乱飞
    
    b. lr_range 测试的 loss 也几乎一致
        layer 0/1 的 loss 极低(<0.1)， layer2开始断层越迁并稳定在 22、23
        另一个信息是每次换层 loss 一开始极高，几步后迅速回落到 22、23

    - 改进思路参考：

    a. 动态选择 Head：不必每个 Token 都使用所有 Heads
    MoH: Multi-Head Attention as Mixture-of-Head Attention — ICML 2025
    https://github.com/SkyworkAI/MoH

    b. Procrustes Head Alignment + Merge
    论文 Align Attention Heads Before Merging Them: An Effective Way for Converting MHA to GQA — Findings of EMNLP 2025
    https://github.com/fpcsong/mha2gqa

2. layer0 时和 layer5、的 GPU memory use 不一致，我怀疑

