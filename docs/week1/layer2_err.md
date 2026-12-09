结论先行
1. group_error 不是“表达能力”指标，而是绝对残差平方和：tr(T) - tr(WᵀC)，没有除以 token 数，也没有除以 target 能量。它的量级被 target 尺度 和 count = num_batches × batch_size × seq_len 主导。
2. layer2 的 1e8→1e11 断层，最可能来自 teacher 自己在 layer2 的激活尺度突变（massive activations / residual norm 突增），而不是 student 在 layer2 突然失去表达能力。layer0/1 的 prefix 几乎精确；layer2 的 prefix drift 仍然很小（lr_range 在 layer1 的 loss<0.1 可以证明）。
3. layer27 跌回 5e10 很可能是旧代码 hidden_states[layer_idx+1] 的最后一层语义假象：transformers 4.57 中 hidden_states[-1] 是 final norm 之后，而 0–26 层的 hidden_states[l+1] 是 pre-norm。我们已用 LayerHiddenCapture 改成 pre-norm，非最后一层 bit-equal。
4. lr_range 的 22–23 与 group_error 同源：都是绝对 MSE/残差，target 在 layer2 跳，它们就一起跳。
5. “换层开头极高、几步后回落”最可能是数据顺序（shuffle=False，每个 layer 都从同一批前几个 batch 开始），而不是 LR 优化；step0 的 lr=1e-6，AdamW 一步更新量级 ~1e-6，不可能让 loss 几步内大幅下降。也可能是上一个 layer sweep 末尾 max_lr=1e-2 的发散尾巴。
1. group_error 到底算的是什么
在 collect_closed_loop_layer_stats（calibration.py:240）里：
prefix = student.model(..., stop_layer=layer_idx)      # calibration.py:301
hidden_states = prefix["last_hidden_state"]
teacher(...)                                            # teacher 自己的完整前向
teacher_next = hidden_capture.output                    # calibration.py:319
teacher_layer_forward(teacher, teacher_layer, hidden_states, ...)  # :320
block_target = teacher_next - hidden_states             # calibration.py:327
注意两个关键点：
- stop_layer=layer_idx 的含义是 只跑 < layer_idx 的层（modeling.py:379 的 num_layers = stop_layer）。所以：
- layer0：prefix = embeddings
- layer1：prefix = student layer0 输出
- layer2：prefix = student layer0+1 输出
- teacher_next 是 teacher 在 teacher 自己的 prefix 上 前向得到的第 layer_idx 层输出，不是 teacher 在 student prefix 上的输出。因此 teacher_next 不受 student drift 影响。
然后 select_group_indices（compression.py:125）对每一层：
G = Σ g gᵀ        # group_gram，g = 选中 GQA 组的 attention 输出（pre-o_proj）
C = Σ g tᵀ        # group_cross_block，t = block_target
T = Σ t tᵀ        # block_gram
W = (G + λI)⁻¹ C
residual = tr(T) - (W * C).sum()     # compression.py:161
也就是：
\[
\text{group\_error} = \sum_{\text{tokens}} \| t - W^\top g \|^2
\]
其中：
- g 只是 选中的 GQA 组的 attention 输出（o_proj 之前），维度是 attention_hidden_size（如 512）。
- t 是 整个 block target（attention + FFN），维度是 hidden_size（如 1024）。
- FFN 分量天然不在 g 的 span 里，所以 group_error 本质上衡量“attention 组能解释多少 block target”，不是最终 student 的误差（student 后面还有 FFN + block_proj，fit_block_projection 会再降 loss）。
- 它 没有除以 count，也没有除以 tr(T)。count = num_batches × batch_size × seq_len（calibration.py:357）。所以 1e8/1e11 是“总和”，不是“平均”，跨层比较必须先归一化。
2. 为什么 layer0/1 特别小
- layer0：stop_layer=0 → prefix = student embeddings。initialize_student_embeddings（compression.py:250）把 teacher 的 embedding、final norm、lm_head 精确拷贝过来，所以 prefix 和 teacher 完全一致，drift=0。target 就是 teacher layer0 的 block 输出，尺度小。
- layer1：prefix = student layer0 输出。prepare 已经对 layer0 做过 initialize_student_layer + fit_block_projection；lr_range 在 layer0 的 loss<0.1 说明 student layer0 输出已经很接近 teacher layer0。所以 layer1 的 prefix drift 很小，target 近似 teacher layer1 的 block 输出，尺度仍小。
- layer2：prefix = student layers0+1。lr_range 在 layer1 的 loss<0.1 说明 layer1 输出也接近 teacher layer1，drift 仍然很小。因此 layer2 的断层 不是 prefix drift 造成的，而是 teacher_next（teacher layer2 输出）本身变大。
也就是说，block_target = teacher_next - student_prefix 的尺度主要由 teacher 自己的 layer L 输出 决定。layer0/1 小、layer2 大，说明 teacher 在 layer2 的输出尺度发生了跳变。
3. layer2 断层的机制
最可能：teacher 的 massive activations / residual norm 突增
Qwen 系列模型在前几层常出现 massive activations（少数维度的激活值比其余维度大 1–2 个数量级），residual stream 的 norm 会在某个早期层突然抬升。你的数据非常像这个模式：
- layer0/1：target 小 → group_error ~1e8，lr loss <0.1
- layer2：target 突然变大 → group_error ~1e11，lr loss ~22
- layer2–18：稳定
- layer15–26：逐渐加速（residual norm 随深度增长）
- layer27：旧代码取到 post-norm，掉回 5e10（见第 5 节）
group_error 和 lr_range 的 MSE 都是 绝对量，target 尺度变大，它们就同步变大。这不代表 student 在 layer2 突然“变笨”。
次要：GROUP_TARGET=block 把 FFN 也算进 target
默认 target="block"（prepare_student.py 的 --group-target 默认 block）用的是 block_target（attention + FFN）。选中的 attention 组无法解释 FFN 分量，所以：
- 当 FFN 占比/尺度变大时，residual ≈ tr(T)，group_error 接近 target 总能量。
- layer2+ 如果 FFN/massive 分量占主导，group_error 就会跳，并且稳定在 target 能量的量级。
还有一个容量因素
student 的 bottleneck 是 attention_hidden_size（如 512），block_proj 是 hidden_size × attention_hidden_size（如 1024×512）。它天然只能表示 1024 维空间里的一个 512 维子空间。如果 teacher 在 layer2 的 massive 维度落在 selected groups 的 attention span 或 512 维瓶颈之外，group_error 会有一个“容量地板”。但这是 target 分布 与 固定瓶颈 的交互，不是 layer2 突然变笨。
如何用代码确认（不改训练逻辑，只加诊断）
1. 在 select_group_indices 里同时记录 trace(target_gram)、trace(attn_gram)、residual、residual / trace(target_gram)、count。如果 trace(target_gram) 在 layer2 跳 ~1000× 而相对误差平滑 → 是尺度问题。
2. 用 --group-target attn 对照跑一次 prepare。如果 attn 的 group_error 平滑、block 的跳 → 是 FFN/massive 分量，不是 attention 组选择。
3. 直接打印 teacher 每层 hidden norm：
out = teacher(input_ids, attention_mask, output_hidden_states=True)
for i, h in enumerate(out.hidden_states):
    print(i, h.float().norm(dim=-1).mean().item(), h.float().abs().max().item())
看 layer2（即 hidden_states[3]）是否突增，以及是否有少数维度特别大。
4. 分别 hook teacher layer2 的 o_proj 输出和 mlp 输出，比较 attention vs FFN 的尺度，确认跳变来自哪一支。
5. 记录 prefix drift ||student_prefix - teacher_prefix||²（teacher prefix 用 hidden_states[layer_idx] 或 hook 的 capture.input），确认 layer2 的 drift 远小于 target 尺度。
4. lr_range 的 loss 为什么也是 22–23
lr_finder.py:201：
loss = F.mse_loss(next_hidden.float(), teacher_hidden.float())
这是 绝对 MSE，不是归一化误差。layer0/1 的 teacher target 小 → <0.1；layer2+ 的 target 大 → 22–23。这和 group_error 是同一个尺度现象。
“换层开头极高、几步后回落”
这 不是 LR 优化 造成的：
- lr_finder.py:185：lr = min_lr * ratio ** step，step0 的 lr = 1e-6（config.sh:71）。
- AdamW 第一步的更新量级 ~lr（约 1e-6），不可能让 loss 在几步内从“极高”掉到 22–23。
更可能的原因：
- run_lr_range.sh 没有传 --shuffle（lr_range_test.py:39 默认 False，:112 shuffle=args.shuffle），所以每个 layer 都从 同一批前几个 batch 开始。如果这几个 batch 是 outlier，就会看到“开头高、几步后回落”。
- 或者你看到的“高点”其实是 上一个 layer sweep 的末尾：max_lr=1e-2 时 loss 发散，接着下一个 layer 从 min_lr=1e-6 开始，看起来像“新 layer 开头高然后回落”。
- 验证：看 SwanLab 的 step/layer/lr：
- 高点在 step=0 且 lr≈1e-6 → 数据顺序问题；
- 高点在 step≈39 且 lr≈1e-2 → 上一个 layer 的发散尾巴。
- 也可以加 --shuffle 重跑，或跳过前 N 个 batch 再开始记录；如果开头高消失 → 数据顺序。
另外，lr_range 的推荐逻辑用 loss_tolerance=5% 是 相对 min loss，所以 target 尺度跳不会直接破坏推荐；但 grad_norm/update_ratio 是绝对量，layer2+ 的 update_ratio 可能被 target 尺度影响，需要结合 update_ratio_limit 看。
5. layer27 为什么跌回 5e10
你跑的版本用的是：
teacher_outputs = teacher(..., output_hidden_states=True)
teacher_next = teacher_outputs.hidden_states[layer_idx + 1]
在 transformers 4.57（本机 smoke 验证过）中：
- hidden_states[1..27] 是各层 pre-norm 输出（即下一层的输入）；
- hidden_states[28] 是 final norm 之后 的 hidden。
所以 layer27 的 target 语义和 0–26 不同，回落是 post-norm 假象，不是 teacher 最后一层真的变小。
我们已经加了 LayerHiddenCapture（compression.py:20），在 collect_closed_loop_layer_stats、fit_block_projection、lr_range_test、train_stage1 里改成 hook 抓目标层的 pre-norm 输出：
- 非最后一层：hook 输出与旧 hidden_states[l+1] bit-equal（tiny Qwen2 已验证）；
- 只有 layer27 会变（改成 pre-norm）。
重跑 prepare + lr_range 后，layer27 应该不再单独 drop。如果仍 drop，说明训练服务器的 transformers 版本不是 4.57 行为，需要打印 hidden_states[28] 和手动 pre-norm 最后一层输出对比确认。
6. 对“表达能力”的判断
group_error 不能直接当“每层表达能力”：
- 它是 attention-only 的绝对残差；
- 受 target 尺度、FFN 占比、token 数影响；
- 不是最终 student 的误差（student 还有 FFN + block_proj）。
真正跨层可比的是：
- relative_error = residual / trace(target_gram)（attention-only 相对误差）；
- group_error / count（per-token）；
- lr_range 的 MSE（已含 FFN + block_proj，是最终 student 的误差）；
- prefix drift（student vs teacher 的逐层偏差）。
判断逻辑：
- 如果 相对误差平滑、绝对 error 在 layer2 跳 → student 没有在 layer2 突然变差，是 teacher target 的尺度/分布突变。
- 如果 相对误差也在 layer2 跳 → 才是 selected groups / 512 维瓶颈在 layer2 真的不够（massive 维度不在 attention span 或 bottleneck 子空间内）。
建议的下一步
先不改训练逻辑，加一轮诊断：
1. select_group_indices 记录 trace(target_gram)、trace(attn_gram)、residual、residual/trace(target_gram)、count；prepare_student.py:172 的 tracker.log 加上这些字段。
2. 用 --group-target attn 对照跑一次 prepare。
3. 打印 teacher 每层 hidden norm / max / per-dim top-k。
4. 重跑 prepare + lr_range（用新的 LayerHiddenCapture 代码）确认 layer27 的 drop 消失。
5. 如果确认是 scale，考虑对蒸馏 loss 做 归一化（relative MSE / cosine / 除以 target variance）或 per-layer loss scale，这比单纯调 LR 更能解决 layer2 的“乱飞”。