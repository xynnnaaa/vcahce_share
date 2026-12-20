q#!/usr/bin/env bash
set -euo pipefail

# Split semantic-v3 by ID_Set, fine-tune with positive + safe hard-negative
# contrastive learning, then evaluate base and selected fine-tuned models on
# exactly the same 20% test CSV and in exactly the same row order.

GPU="${GPU:-1}"
DATASET="${DATASET:-/data1/zhengzishan/semcache/ucloud/ucloud_labeled_desensitized_refined_semantic_v3.csv}"
BASE_MODEL="${BASE_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5}"
SPLIT_DIR="${SPLIT_DIR:-/data1/zhengzishan/semcache/ucloud/splits_semantic_v3_dev80_test20_seed42}"
FINETUNED_MODEL="${FINETUNED_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5-ucloud-semantic-v3-qdoc-w07}"
RESULT_ROOT="${RESULT_ROOT:-/data1/zhengzishan/results/ucloud_semantic_v3_base_vs_finetuned_test20}"
TASK_TMPDIR="${TASK_TMPDIR:-/data1/zhengzishan/tmp}"

QUESTION_WEIGHT="${QUESTION_WEIGHT:-0.7}"
MIN_OBSERVATIONS="${MIN_OBSERVATIONS:-3}"
DELTA="${DELTA:-0.03}"
EPOCHS="${EPOCHS:-10}"
SEED="${SEED:-42}"

mkdir -p "$TASK_TMPDIR"
export TMPDIR="$TASK_TMPDIR"
export TMP="$TASK_TMPDIR"
export TEMP="$TASK_TMPDIR"

if [[ ! -f "$DATASET" ]]; then
  echo "Dataset not found: $DATASET" >&2
  exit 1
fi
if [[ ! -d "$BASE_MODEL" ]]; then
  echo "Base model not found: $BASE_MODEL" >&2
  exit 1
fi

echo "[1/3] Split by ID_Set and fine-tune"
CUDA_VISIBLE_DEVICES="$GPU" poetry run python -m benchmarks.train_ucloud_qdoc_embedding \
  --dataset "$DATASET" \
  --base-model "$BASE_MODEL" \
  --output-model "$FINETUNED_MODEL" \
  --split-dir "$SPLIT_DIR" \
  --device cuda \
  --train-ratio 0.8 \
  --validation-ratio 0.1 \
  --question-weight "$QUESTION_WEIGHT" \
  --epochs "$EPOCHS" \
  --batch-size 16 \
  --eval-batch-size 64 \
  --lr 5e-7 \
  --temperature 0.05 \
  --max-length 512 \
  --positives-per-group 8 \
  --negative-loss-weight 0.1 \
  --negative-similarity-margin 0.65 \
  --hard-negatives-per-anchor 4 \
  --hard-negative-mining-batch-size 128 \
  --hard-negative-min-similarity 0.55 \
  --hard-negative-max-similarity 0.85 \
  --hard-negative-max-response-similarity 0.70 \
  --evaluation-steps 10 \
  --seed "$SEED"

TEST_CSV="$SPLIT_DIR/ucloud_labeled_test.csv"
if [[ ! -f "$TEST_CSV" ]]; then
  echo "Test CSV was not created: $TEST_CSV" >&2
  exit 1
fi
if [[ ! -d "$FINETUNED_MODEL" ]]; then
  echo "Selected model was not created: $FINETUNED_MODEL" >&2
  exit 1
fi

evaluate() {
  local name="$1"
  local model="$2"

  CUDA_VISIBLE_DEVICES="$GPU" poetry run python -m benchmarks.benchmark_ucloud \
    --dataset "$TEST_CSV" \
    --embedding-model-path "$model" \
    --device cuda \
    --min-observations "$MIN_OBSERVATIONS" \
    --question-weight "$QUESTION_WEIGHT" \
    --delta "$DELTA" \
    --seed "$SEED" \
    --output-dir "$RESULT_ROOT/$name"
}

echo "[2/3] Evaluate base model on the fixed test set"
evaluate base "$BASE_MODEL"

echo "[3/3] Evaluate validation-selected fine-tuned model on the same test set"
evaluate finetuned_best_validation "$FINETUNED_MODEL"

echo "Done."
echo "Splits: $SPLIT_DIR"
echo "Model selection summary: $SPLIT_DIR/qdoc_model_selection.json"
echo "Selected model: $FINETUNED_MODEL"
echo "Base results: $RESULT_ROOT/base"
echo "Fine-tuned results: $RESULT_ROOT/finetuned_best_validation"
