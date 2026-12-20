#!/usr/bin/env bash
set -euo pipefail

# Retrain on the original UCloud labels, select the checkpoint with the lowest
# single-step training loss among evaluation steps, and benchmark that exact
# checkpoint on both the train and test splits.

GPU="${GPU:-1}"
ORIGINAL_DATASET="${ORIGINAL_DATASET:-/data1/zhengzishan/semcache/ucloud/ucloud_labeled_desensitized.csv}"
BASE_MODEL="${BASE_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5}"
OUTPUT_MODEL="${OUTPUT_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5-ucloud-posneg-bestloss-run}"
BEST_LOSS_MODEL="${OUTPUT_MODEL}-best-train-loss"
SPLIT_DIR="${SPLIT_DIR:-/data1/zhengzishan/semcache/ucloud/splits_bestloss_train80_val10_seed42}"
RESULT_ROOT="${RESULT_ROOT:-/home/zhengzishan/results/ucloud_bestloss_train_test}"

EPOCHS="${EPOCHS:-10}"
EVALUATION_STEPS="${EVALUATION_STEPS:-10}"
QUESTION_WEIGHT="${QUESTION_WEIGHT:-0.7}"
MIN_OBS="${MIN_OBS:-3}"
DELTA="${DELTA:-0.03}"
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_BASE="${RUN_BASE:-1}"
RUN_BEST_LOSS="${RUN_BEST_LOSS:-1}"

if [[ ! -f "$ORIGINAL_DATASET" ]]; then
  echo "Original CSV not found: $ORIGINAL_DATASET" >&2
  exit 1
fi
if [[ ! -d "$BASE_MODEL" ]]; then
  echo "Base model not found: $BASE_MODEL" >&2
  exit 1
fi

if [[ "$RUN_TRAIN" == "1" ]]; then
CUDA_VISIBLE_DEVICES="$GPU" poetry run python -m benchmarks.train_ucloud_qdoc_embedding \
  --dataset "$ORIGINAL_DATASET" \
  --base-model "$BASE_MODEL" \
  --output-model "$OUTPUT_MODEL" \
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
  --evaluation-steps "$EVALUATION_STEPS" \
  --seed 42
fi

if [[ ! -d "$BEST_LOSS_MODEL" ]]; then
  echo "Lowest-loss checkpoint was not created: $BEST_LOSS_MODEL" >&2
  exit 1
fi

run_benchmark() {
  local split_name="$1"
  local csv_path="$2"
  local model_name="$3"
  local model_path="$4"
  if [[ ! -f "$csv_path" ]]; then
    echo "Split CSV not found: $csv_path" >&2
    exit 1
  fi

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

if [[ "$RUN_BASE" == "1" ]]; then
  run_benchmark train "$SPLIT_DIR/ucloud_labeled_train.csv" base "$BASE_MODEL"
  run_benchmark test "$SPLIT_DIR/ucloud_labeled_test.csv" base "$BASE_MODEL"
fi
if [[ "$RUN_BEST_LOSS" == "1" ]]; then
  run_benchmark train "$SPLIT_DIR/ucloud_labeled_train.csv" best_loss "$BEST_LOSS_MODEL"
  run_benchmark test "$SPLIT_DIR/ucloud_labeled_test.csv" best_loss "$BEST_LOSS_MODEL"
fi

echo "Lowest-loss checkpoint: $BEST_LOSS_MODEL"
echo "Train base results: $RESULT_ROOT/train_base"
echo "Train best-loss results: $RESULT_ROOT/train_best_loss"
echo "Test base results: $RESULT_ROOT/test_base"
echo "Test best-loss results: $RESULT_ROOT/test_best_loss"
