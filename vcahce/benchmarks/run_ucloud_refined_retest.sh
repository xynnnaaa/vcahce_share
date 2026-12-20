#!/usr/bin/env bash
set -euo pipefail

# Split the refined labels 80/20, then evaluate only the unfine-tuned base model.

GPU="${GPU:-1}"
MIN_OBS="${MIN_OBS:-3}"
DELTA="${DELTA:-0.03}"
QUESTION_WEIGHT="${QUESTION_WEIGHT:-0.7}"
DATASET="${DATASET:-/data1/zhengzishan/semcache/ucloud/ucloud_labeled_desensitized_refined_refund402.csv}"
SPLIT_DIR="${SPLIT_DIR:-/data1/zhengzishan/semcache/ucloud/splits_refined402_train80_test20_seed42}"
TEST_CSV="$SPLIT_DIR/ucloud_labeled_test.csv"
BASE_MODEL="${BASE_MODEL:-/data2/zhengzishan/models/bge-base-zh-v1.5}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/zhengzishan/results/ucloud_refined402_base_test20_min${MIN_OBS}}"

if [[ ! -f "$DATASET" ]]; then
  echo "Refined source CSV not found: $DATASET" >&2
  exit 1
fi
if [[ ! -d "$BASE_MODEL" ]]; then
  echo "Base model not found: $BASE_MODEL" >&2
  exit 1
fi

poetry run python -m benchmarks.split_ucloud_idset \
  --dataset "$DATASET" \
  --output-dir "$SPLIT_DIR" \
  --train-ratio 0.8 \
  --seed 42

CUDA_VISIBLE_DEVICES="$GPU" poetry run python -m benchmarks.benchmark_ucloud \
  --dataset "$TEST_CSV" \
  --embedding-model-path "$BASE_MODEL" \
  --device cuda \
  --min-observations "$MIN_OBS" \
  --question-weight "$QUESTION_WEIGHT" \
  --delta "$DELTA" \
  --seed 42 \
  --output-dir "$OUTPUT_DIR"

echo "Base-model test complete: $OUTPUT_DIR"
