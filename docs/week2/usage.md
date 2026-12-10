输出目录改为数字 run id（从 1 开始，自动取当前最大 id + 1）：

```text
output/
  1/
    prepare/student.pt
    stage1/student.pt
    stage2/student.pt
    teacher_stage2/teacher.pt
    quick_eval/
      prepare/results.json
      stage1/results.json
      stage2/results.json
      teacher/results.json
    lm_eval/
      prepare/
      stage1/
      stage2/
      teacher/
    lm_eval_summary.json
```

- `run_prepare.sh`：写 `prepare/`
- `run_stage1.sh`：读 `prepare/`，写 `stage1/`
- `run_stage2.sh`：读 `stage1/`，写 `stage2/`
- 三者互不覆盖。
- 同一 run id 重跑会覆盖对应目录；想新建一次实验直接跑 `run_all.sh`，会自动分配下一个 id；也可 `RUN_ID=5 bash scripts/run_all.sh`。
- 单独跑 `run_prepare.sh` 默认新建下一个 run；`run_stage1.sh` / `run_stage2.sh` / eval 默认复用最新 run，也可 `RUN_ID=5 bash scripts/run_stage1.sh`。

## Eval 三个阶段

`run_quick_eval.sh` 和 `run_lm_eval.sh` 默认依次评估 `prepare stage1 stage2`，输出分别写到：

```text
output/<id>/quick_eval/<stage>/
output/<id>/lm_eval/<stage>/
```

只测某几个阶段：

```bash
EVAL_STAGES="stage2" bash scripts/run_quick_eval.sh
EVAL_STAGES="prepare stage1 stage2" bash scripts/run_lm_eval.sh
```

eval 只跑 student；`TOKENIZER` 默认指向原始 Qwen3-0.6B-Base，仅作 tokenizer。

`run_lm_eval.sh` 结束后会把各 stage 的核心分数汇总到：

```text
output/<id>/lm_eval_summary.json
```

该文件包含：

- `stages.<stage>.tasks.<task>.metrics`：每个 task 的 `acc`、`acc_norm`、`*_stderr` 等；
- `stages.<stage>.average`：该 stage 跨 task 的平均分；
- `rows`：`stage/task/metric/value` 长表，适合直接转成 DataFrame 绘图。

可用 `LM_EVAL_SUMMARY=/path/to/summary.json` 覆盖输出位置。

## 自动 Batch Size 与 Stage2 DeepSpeed

Stage1 仍使用 `torchrun` + per-layer DDP；Stage2 可选 DeepSpeed ZeRO-2。Stage1/Stage2 的 batch probe 可分别开关：

```text
stage1: probe 默认关闭，STAGE1_BATCH_SIZE=512
stage2: probe 默认开启，STAGE2_BATCH_SIZE=32 仅作为关闭 probe 时的 fallback
```

分别设置开关：

```bash
STAGE1_AUTO_BATCH_SIZE=1 bash scripts/run_stage1.sh
STAGE1_AUTO_BATCH_SIZE=0 bash scripts/run_stage1.sh
STAGE2_AUTO_BATCH_SIZE=1 bash scripts/run_stage2.sh
STAGE2_AUTO_BATCH_SIZE=0 bash scripts/run_stage2.sh
```

`AUTO_BATCH_SIZE` 只作为两阶段的默认 fallback；显式设置 `STAGE1_AUTO_BATCH_SIZE` / `STAGE2_AUTO_BATCH_SIZE` 优先：

```bash
AUTO_BATCH_SIZE=1 bash scripts/run_all.sh   # 两个阶段都 probe
AUTO_BATCH_SIZE=0 bash scripts/run_all.sh   # 两个阶段都关闭
```

probe 结果写到：

```text
output/<id>/batch_probe/stage1.json
output/<id>/batch_probe/stage2.json
```

可调参数：

```bash
BATCH_PROBE_MAX=2048 \
BATCH_PROBE_MIN_DELTA=16 \
BATCH_PROBE_SAFETY=0.8 \
BATCH_PROBE_DEVICE=cuda:0 \
bash scripts/run_all.sh
```

- `BATCH_PROBE_MAX`：搜索上限，超过就封顶。
- `BATCH_PROBE_MIN_DELTA`：二分搜索最小间隔，默认 16；good/bad 差距小于等于 16 就停止，不再细分。
- `BATCH_PROBE_SAFETY`：显存预算比例，默认 0.8。probe 先找最大安全 batch，取它的 `peak_gib`，预算 = `max_safe_peak_gib * safety`，再选不超过该预算的最大 batch 作为推荐值。
- probe 只跑单卡，不包含 DDP/DeepSpeed 分片开销。
- Stage2 probe 使用完整 student + teacher、完整 AdamW 和分块 fp32 KL，接近 DDP 显存；DeepSpeed ZeRO-2 会省 optimizer/grad 显存，因此 probe 推荐值偏保守（实际 DS 往往能跑更大 batch）。
- probe 开启时会在对应阶段覆盖 `STAGE1_BATCH_SIZE` / `STAGE2_BATCH_SIZE`。

Stage2 DeepSpeed 通过 `STAGE2_USE_DEEPSPEED=1` 开启，配置文件为 `scripts/deepspeed/stage2_zero2.json`：

```bash
STAGE2_USE_DEEPSPEED=1 STAGE2_DEEPSPEED_CONFIG=scripts/deepspeed/stage2_zero2.json STAGE2_BATCH_SIZE=32 bash scripts/run_stage2.sh
```

回退到 DDP：

```bash
STAGE2_USE_DEEPSPEED=0 bash scripts/run_stage2.sh
```

Stage2 的 KL 默认按 token 分块计算，避免 full `[B,T,V]` fp32 临时量，并按有效 token 数归一化；可用 `STAGE2_KL_CHUNK_TOKENS=256` 调整每块 token 数。

DeepSpeed 依赖已写入 `requirements.txt`；缺少时 stage2 会报安装错误。Stage1 不接 DeepSpeed。stage2 每 `LOG_EVERY` 步会记录 `step_s`、`tok/s`、`peak_mem_gb`，可直接比较 DDP 与 DeepSpeed。

## 默认 LR 与 warmup

不跑 per-layer LR 推荐时，stage1/stage2 使用简单默认值：

```text
STAGE1_LR=3e-4    STAGE1_WARMUP_STEPS=50
STAGE2_LR=1e-4    STAGE2_WARMUP_STEPS=200
```

warmup 是线性 warmup，按 optimizer step 计数；`warmup_steps=0` 表示关闭。

JSON 使用规则：

- `RUN_LR_TEST=0`（默认）不会生成 `lr_recommendations.json`，stage1 也不会自动读取同目录下的旧 JSON。
- `RUN_LR_TEST=1` 时，stage1 会在同 run 的 `lr_recommendations.json` 存在时自动使用。
- 想手动指定：`STAGE1_LR_JSON=/path/to.json bash scripts/run_stage1.sh`。
- 想关闭自动读取：`STAGE1_USE_LR_JSON=0`。

## Teacher eval

单独跑原始 teacher 的 quick_eval + lm_eval：

```bash
bash scripts/eval_teacher.sh
```

默认挂到最新数字 run；也可指定：

```bash
RUN_ID=3 bash scripts/eval_teacher.sh
```

输出：

```text
output/<id>/quick_eval/teacher/results.json
output/<id>/lm_eval/teacher/
```

只跑其中一种：

```bash
EVAL_TEACHER_QUICK=0 bash scripts/eval_teacher.sh
EVAL_TEACHER_LM=0 bash scripts/eval_teacher.sh
```

## Teacher Stage2 CE 训练

用同一份数据单独微调 teacher，只计算 CE loss，不加载 student，也不加 KL/hidden/router loss：

```bash
bash scripts/run_teacher.sh
```

默认复用 stage2 的 `SEQ_LEN`、batch（`STAGE2_AUTO_BATCH_SIZE=1` 且 `batch_probe/stage2.json` 存在时读推荐值，否则用 `STAGE2_BATCH_SIZE`）、`STAGE2_EPOCHS`、`STAGE2_MAX_STEPS`、`STAGE2_LR`、warmup 和 seed，输出到：

```text
output/<id>/teacher_stage2/teacher.pt
```

可用参数：

```bash
TEACHER_BATCH_SIZE=8 bash scripts/run_teacher.sh
TEACHER_USE_DEEPSPEED=0 bash scripts/run_teacher.sh
TEACHER_DEEPSPEED_CONFIG=scripts/deepspeed/stage2_zero2.json bash scripts/run_teacher.sh
TEACHER_STAGE2_DIR=/path/to/teacher_stage2 bash scripts/run_teacher.sh
```

默认使用 DeepSpeed ZeRO-2；训练结束后只保存 `teacher.pt` state dict，不自动跑 eval。评估时需自行把该 state dict 加载回 Qwen3 结构。

## Quick eval 数据

默认 `DATASET_SPLIT=train`，和训练同一 split，因此是训练过的数据，只适合 sanity check；不是 held-out。`EVAL_MAX_BATCHES=200` 是**每个 rank**的上限；总位置数约为：

```text
200 * BATCH_SIZE * NPROC_PER_NODE * SEQ_LEN
```

默认 `4 * 8 * 1024`：单 rank 0.82M，8 卡约 6.55M 个 token 位置（含 padding）。若 10BT ≈ 10B tokens，约 0.066%。

## run_all逻辑

run_all.sh 先新建下一个 RUN_ID，然后依次执行：prepare → 可选 LR 测试 → stage1 → stage2 → quick_eval（评估 prepare/stage1/stage2）→ 可选 lm_eval。任一步失败即停止；默认 RUN_LM_EVAL=1，没装 lm_eval 时用 RUN_LM_EVAL=0。