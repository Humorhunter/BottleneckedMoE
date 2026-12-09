# 组会1：

## 1.

Qwen0.6B 暂时做快速验证，如果 loss 一直异常考虑用 Qwen4/8B

loop choice --> 优先 Teacher - student 

## 2. 进一步：

直接从头到尾一起训(stage2)，然后层内的loss只是做一个辅助loss

思路：因为student小了，不可能每次都对齐，只要求输出对齐。现在可以给每层loss加权重，重点越靠后越重要（2^x/2^n），消融可以直接只看最后。

这样是不是不必须 close/open loop，二者都行（对比）

## 3. attention 选取:

0. 8 -> 2（当前）
1. attention 聚类 merge
    Procrustes Head Alignment + Merge
    论文 Align Attention Heads Before Merging Them: An Effective Way for Converting MHA to GQA — Findings of EMNLP 2025
    https://github.com/fpcsong/mha2gqa
2. moe attention
    动态选择 Head：不必每个 Token 都使用所有 Heads
    MoH: Multi-Head Attention as Mixture-of-Head Attention — ICML 2025
    https://github.com/SkyworkAI/MoH

## 4. Mask

重点关注 FFN 处

通道数（维度）D -> d

相当于每个通道都是一个 Expert

然后我们的维度压缩就是选 d 个 expert

和传统 MoE 的区别是?

师兄我们下午讨论的那个Mask，我知道是 D 个通道选 d 个，那原来的teacher模型是 D 维的还是 d 维的?

传统 MoE 维度统一？

---

训练时候整体 loss 正常，部分突然出现跳跃

RUN_ID=1 bash scripts/run_stage1.sh
RUN_ID=1 bash scripts/run_stage2.sh

---

export CACHE="$PWD/models/.lm_eval_cache"                                                                                                                              
export HF_ENDPOINT="https://hf-mirror.com"                                                                                                                             
export HF_HUB_DISABLE_XET=1                                                                                                                                            
export HF_HOME="$CACHE/hf_home"                                                                                                                                        
export HF_HUB_CACHE="$HF_HOME/hub"                                                                                                                                     
export HF_DATASETS_CACHE="$CACHE/datasets"                                                                                                                             
export HF_HUB_OFFLINE=0                                                                                                                                                
export HF_DATASETS_OFFLINE=0                                                                                                                                           
                                                                                                                                                                       
python - <<'PY'                                                                                                                                                        
from lm_eval.tasks import get_task_dict                                                                                                                                
                                                                                                                                                                       
tasks = [                                                                                                                                                              
    "hellaswag",                                                                                                                                                       
    "arc_easy",                                                                                                                                                        
    "arc_challenge",                                                                                                                                                   
    "piqa",                                                                                                                                                            
    "winogrande",
    "boolq",
]
task_dict = get_task_dict(tasks)
print("downloaded tasks:", sorted(task_dict))
PY