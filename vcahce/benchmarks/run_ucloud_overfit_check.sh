#!/usr/bin/env bash
set -euo pipefail

# Retrain with positive and mined negative samples, then compare the base and
# newly fine-tuned models on the original train/test splits.

GPU="${GPU:-1}"
ORIGINAL_DATASET="${ORIGINAL_DATASET:-/data1/zhengzishan/semcache/ucloud/ucloud_labeled_desensitized.csv}"
SPLIT_DIR="${SPLIT_DIR:-/data1/zhengzishan/semcache/ucloud/splits_qdoc_train80_val10_seed42}"
TRAIN_CSV="${TRAIN_CSV:-$SPLIT_DIR/ucloud_labeled_train.csv}"
TEST_CSV="${TEST_CSV:-$SPLIT_DIR/ucloud_labeled_test.csv}"
BASE_MODEL="${BASE_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5}"
FINETUNED_MODEL="${FINETUNED_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5-ucloud-qdoc-posneg-retrain-seed42}"
TRAIN_LOSS_MODEL="${TRAIN_LOSS_MODEL:-${FINETUNED_MODEL}-best-train-loss}"
RESULT_ROOT="${RESULT_ROOT:-/home/zhengzishan/results/ucloud_posneg_retrain_overfit_check}"
MIN_OBS="${MIN_OBS:-3}"
DELTA="${DELTA:-0.03}"
QUESTION_WEIGHT="${QUESTION_WEIGHT:-0.7}"
EPOCHS="${EPOCHS:-10}"

if [[ ! -f "$ORIGINAL_DATASET" ]]; then
  echo "Original CSV not found: $ORIGINAL_DATASET" >&2
  exit 1
fi
if [[ ! -d "$BASE_MODEL" ]]; then
  echo "Base model not found: $BASE_MODEL" >&2
  exit 1
fi

# train_ucloud_qdoc_embedding recreates and overwrites train/validation/test
# from the original CSV before fitting. The selected output is the checkpoint
# with the highest validation online weighted Recall@1.
CUDA_VISIBLE_DEVICES="$GPU" poetry run python -m benchmarks.train_ucloud_qdoc_embedding \
  --dataset "$ORIGINAL_DATASET" \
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
  --seed 42

if [[ ! -d "$FINETUNED_MODEL" ]]; then
  echo "Training finished without creating model: $FINETUNED_MODEL" >&2
  exit 1
fi
if [[ ! -d "$TRAIN_LOSS_MODEL" ]]; then
  echo "Lowest-train-loss model not found: $TRAIN_LOSS_MODEL" >&2
  exit 1
fi

run_one() {
  local split_name="$1"
  local csv_path="$2"
  local model_name="$3"
  local model_path="$4"

  CUDA_VISIBLE_DEVICES="$GPU" poetry run python -m benchmarks.benchmark_ucloud \
    --dataset "$csv_path" \
    --embedding-model-path "$model_path" \
    --device cuda \
    --min-observations "$MIN_OBS" \
    --question-weight "$QUESTION_WEIGHT" \
    --delta "$DELTA" \
    --seed 42 \
    --output-dir "$RESULT_ROOT/${split_name}_${model_name}"
}

run_one train "$TRAIN_CSV" base "$BASE_MODEL"
run_one train "$TRAIN_CSV" best_train_loss "$TRAIN_LOSS_MODEL"
run_one test "$TEST_CSV" base "$BASE_MODEL"
run_one test "$TEST_CSV" best_validation_recall "$FINETUNED_MODEL"

echo "Overfitting comparison complete: $RESULT_ROOT"
echo "Compare hit rate, hit precision, recall and F1 for:"
echo "  train_base vs train_best_train_loss"
echo "  test_base  vs test_best_validation_recall"
