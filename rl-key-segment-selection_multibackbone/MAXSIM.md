# 英文关键词 MaxSim 实验

每个阶段显式传 `--similarity-mode maxsim`。省略时仍为 `concatenated_cosine`。标签脚本请用当前仓库版本，已生成的标签和旧实验目录里复制的脚本不会自动切换。

对每个选中的候选词或短语单独用冻结 BGE 编码并归一化。设两侧分别有 m 和 n 个向量，C 为两侧的余弦矩阵。分数为

    0.5 * (mean_i max_j C[i,j] + mean_j max_i C[i,j])

两个方向都忽略 padding，保留负余弦，分值范围为 [-1, 1]。没有执行 (s+1)/2。重复文本若来自不同下标且未开启去重，会分别参与平均。一个名词短语始终作为一个向量。

## 复用 Classification 配置

以下示例只运行指定步骤。先将 OUT 设置为 /data1 下的新目录。不要复用正在写入的训练目录。三组 η 实验可分别传入 0.0003、0.01、0.03。

```bash
set -euo pipefail
cd /home/zhengzishan/Semantic_Caching_MVR/vcahce
CODE=../rl-key-segment-selection_multibackbone
SRC=/data1/zhengzishan/SemBenchmarkClassification/selector_bce_specificity_HGZFiO
BGE=/data2/zhengzishan/models/bge-base-en-v1.5
MODE=maxsim
ETA=0.003
: "${OUT:?请先 export OUT 为新的实验目录}"
mkdir "$OUT"
OUT=$(realpath "$OUT")
mkdir "$OUT/runtime"
export TMPDIR="$OUT/runtime" MPLCONFIGDIR="$OUT/runtime/mpl" KEY_SELECTOR_LONG_CANDIDATES=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
for split in train validation; do
  pools=()
  if [[ "$split" == train ]]; then
    pools=(--pools "$SRC/train_hard_negative_pools.json")
  fi
  poetry run python "$CODE/generate_specificity_labels.py" \
    --input "$SRC/${split}_segments.jsonl" \
    --output "$OUT/${split}_specificity_labeled.jsonl" \
    --embedding-model "$BGE" --device cuda --batch-size 256 \
    --eta "$ETA" --min-keywords 2 --max-keywords 4 --seed 42 \
    --similarity-mode "$MODE" "${pools[@]}"
done

poetry run python "$CODE/train_key_segment_selector_teacher_forcing.py" \
  --train-jsonl "$OUT/train_specificity_labeled.jsonl" \
  --validation-jsonl "$OUT/validation_specificity_labeled.jsonl" \
  --validation-reward-pairs "$SRC/validation_pairs_unique.jsonl" \
  --reward-min-k 2 --label-field llm_prompt_keyword_indices \
  --embedding-model "$BGE" --output-dir "$OUT/sft" --device cuda \
  --epochs 200 --batch-size 32 --embedding-batch-size 256 --lr 1e-5 \
  --weight-decay 1e-4 --gradient-clip 1 --hidden-dim 256 --encoder-layers 2 \
  --attention-heads 4 --max-k 4 --patience 200 --seed 42 --similarity-mode "$MODE"
```

## RL 和测试的开关位置

- 纯 Selector 直接运行 `train_key_segment_selector_rl4co.py` 或联合训练运行 `train_generation_augmented_selector_rl.py`，用上面的新标签作为 prompt catalog，传入 `--selector-init-checkpoint "$OUT/sft/best_validation_reward.ckpt" --similarity-mode "$MODE"`。保留原来的动态正负样本设置和全文难负例池。两个分支分别指定新的输出目录。
- 纯 Selector 用 `run_train_plot_benchmark.sh` 时，放在分隔符 `--` 后面。脚本会自动传递到 best 和 last 两次测试。
- 单独运行 `benchmarks.benchmark_ucloud` 或 `benchmarks.benchmark_generation_augmented_selector` 时，传 `--similarity-mode maxsim` 或旧别名 `--selector-similarity-mode maxsim`，二选一。保持 `--selector-filter-profile classification --key-selector-min-k 2 --key-selector-max-k 4 --selector-rerank-top-k 30`。先以原文向量做粗召回，再使用 MaxSim 重排并把分数交给 vCache。审计中的 selected_text 仅供阅读。
- 联合模型把每侧非空摘要编码成一个额外向量，与该侧所有关键词向量一起匹配。空摘要不计入分母。纯 Generator 没有候选选择，未改动。
- 旧版 MR 的 `generate_heuristic_sft_labels.py` 同样接受该开关。其空选择沿用空字符串向量，精确 MaxSim 需要逐对计算，无法使用拼接余弦的向量求和捷径。大规模实验优先使用基于固定样本对的新版 BCE。
- 新版 BCE 初始化时保留原始全文向量作为另一侧的单向量参考，随后按实际候选集合匹配。SFT 的 Teacher Forcing 损失不变，仅验证 Reward 的评分方式改变。固定校准器和 RL 可学习校准器沿用原配置。不要用历史拼接模式的 Reward 数值直接判断新模式的缓存效果。
