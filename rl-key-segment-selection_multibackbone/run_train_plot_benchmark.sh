#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Train a key selector, plot epoch metrics, then benchmark best and last checkpoints.

Usage:
  run_train_plot_benchmark.sh \
    [--train-jsonl PATH] \
    --prompt-catalog PATH \
    --validation-jsonl PATH \
    --benchmark-dataset PATH \
    --embedding-model PATH \
    --model-output-dir PATH \
    --benchmark-output-dir PATH \
    [pipeline options] -- [additional training options]

Pipeline options:
  --cuda-device N             CUDA_VISIBLE_DEVICES value (default: 0)
  --tmpdir PATH               Temporary directory (default: /tmp)
  --vcache-dir PATH           Poetry project containing benchmarks (default below)
  --selector-dir PATH         Directory containing this script (auto-detected)
  --dialogue-id-column NAME   Benchmark dialogue column (default: dialogue_id)
  --benchmark-min-observations N  Benchmark reuse threshold (default: 3)
  --benchmark-delta VALUE     Benchmark confidence delta (default: 0.03)
  --benchmark-word-tokenizer NAME  Override the benchmark selector tokenizer
  --skip-training             Reuse checkpoints and metrics already in model output
  --no-shuffle                Disable benchmark shuffle
  --no-exclude-same-dialogue  Allow neighbors from the same dialogue
  --help

Everything after -- is passed to train_key_segment_selector_rl4co.py. Do not
repeat an option: duplicate options are rejected because argparse silently uses
the final value. Training min/max-k and selector behavior are copied into both
benchmark runs automatically.

Use --similarity-mode maxsim after -- for symmetric keyword MaxSim in RL and both benchmarks.

Optional training flags after -- (dynamic pairs only):
  --hard-negative-sampling --hard-negative-ratio 0.5 --hard-negative-top-k 32
  --hard-negative-mode full_prompt   Mine once from training prompts (default)
  --hard-negative-mode selected_keywords --hard-negative-refresh-epochs 5
  --hard-negative-pools PATH         Use ranked pair_index JSON with full_prompt
The remaining negatives use the original random sampler. Evaluation pairs stay fixed.
EOF
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SELECTOR_DIR="$SCRIPT_DIR"
VCACHE_DIR="/home/zhengzishan/Semantic_Caching_MVR/vcahce"
CUDA_DEVICE="0"
TMP_DIR="/tmp"
DIALOGUE_ID_COLUMN="dialogue_id"
BENCHMARK_MIN_OBSERVATIONS="3"
BENCHMARK_DELTA="0.03"
BENCHMARK_WORD_TOKENIZER=""
SHUFFLE=1
EXCLUDE_SAME_DIALOGUE=1
SKIP_TRAINING=0

TRAIN_JSONL=""
PROMPT_CATALOG=""
VALIDATION_JSONL=""
BENCHMARK_DATASET=""
EMBEDDING_MODEL=""
MODEL_OUTPUT_DIR=""
BENCHMARK_OUTPUT_DIR=""
TRAIN_ARGS=()

while (($#)); do
  case "$1" in
    --train-jsonl) TRAIN_JSONL="$2"; shift 2 ;;
    --prompt-catalog) PROMPT_CATALOG="$2"; shift 2 ;;
    --validation-jsonl) VALIDATION_JSONL="$2"; shift 2 ;;
    --benchmark-dataset) BENCHMARK_DATASET="$2"; shift 2 ;;
    --embedding-model) EMBEDDING_MODEL="$2"; shift 2 ;;
    --model-output-dir) MODEL_OUTPUT_DIR="$2"; shift 2 ;;
    --benchmark-output-dir) BENCHMARK_OUTPUT_DIR="$2"; shift 2 ;;
    --cuda-device) CUDA_DEVICE="$2"; shift 2 ;;
    --tmpdir) TMP_DIR="$2"; shift 2 ;;
    --vcache-dir) VCACHE_DIR="$2"; shift 2 ;;
    --selector-dir) SELECTOR_DIR="$2"; shift 2 ;;
    --dialogue-id-column) DIALOGUE_ID_COLUMN="$2"; shift 2 ;;
    --benchmark-min-observations) BENCHMARK_MIN_OBSERVATIONS="$2"; shift 2 ;;
    --benchmark-delta) BENCHMARK_DELTA="$2"; shift 2 ;;
    --benchmark-word-tokenizer) BENCHMARK_WORD_TOKENIZER="$2"; shift 2 ;;
    --skip-training) SKIP_TRAINING=1; shift ;;
    --no-shuffle) SHUFFLE=0; shift ;;
    --no-exclude-same-dialogue) EXCLUDE_SAME_DIALOGUE=0; shift ;;
    --help|-h) usage; exit 0 ;;
    --) shift; TRAIN_ARGS=("$@"); break ;;
    *) echo "Unknown pipeline option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

required=(
  PROMPT_CATALOG VALIDATION_JSONL BENCHMARK_DATASET
  EMBEDDING_MODEL MODEL_OUTPUT_DIR BENCHMARK_OUTPUT_DIR
)
for variable in "${required[@]}"; do
  if [[ -z "${!variable}" ]]; then
    echo "Missing required option for ${variable}" >&2
    usage >&2
    exit 2
  fi
done

for path in "$PROMPT_CATALOG" "$VALIDATION_JSONL" "$BENCHMARK_DATASET"; do
  [[ -f "$path" ]] || { echo "Input file not found: $path" >&2; exit 2; }
done
if [[ -n "$TRAIN_JSONL" && ! -f "$TRAIN_JSONL" ]]; then
  echo "Input file not found: $TRAIN_JSONL" >&2
  exit 2
fi
[[ -d "$EMBEDDING_MODEL" ]] || { echo "Embedding model not found: $EMBEDDING_MODEL" >&2; exit 2; }
[[ -d "$VCACHE_DIR" ]] || { echo "vCache directory not found: $VCACHE_DIR" >&2; exit 2; }
[[ -f "$SELECTOR_DIR/train_key_segment_selector_rl4co.py" ]] || {
  echo "Training script not found under: $SELECTOR_DIR" >&2
  exit 2
}

mkdir -p "$TMP_DIR" "$MODEL_OUTPUT_DIR" "$BENCHMARK_OUTPUT_DIR"

# Reject duplicate and pipeline-owned training options. The latter are supplied
# once below so logs and derived benchmark settings cannot silently diverge.
declare -A SEEN_OPTIONS=()
pipeline_owned=(
  --train-jsonl --prompt-catalog-id-overrides --validation-jsonl
  --embedding-model --output-dir --device --selection-example-log
  --epoch-metrics-log --train-error-audit-log
)
is_pipeline_owned() {
  local option="$1"
  local owned
  for owned in "${pipeline_owned[@]}"; do
    [[ "$option" == "$owned" ]] && return 0
  done
  return 1
}

for argument in "${TRAIN_ARGS[@]}"; do
  [[ "$argument" == --* ]] || continue
  option="${argument%%=*}"
  if is_pipeline_owned "$option"; then
    echo "Training option is managed by the pipeline and must precede --: $option" >&2
    exit 2
  fi
  if [[ -n "${SEEN_OPTIONS[$option]:-}" ]]; then
    echo "Duplicate training option: $option" >&2
    exit 2
  fi
  SEEN_OPTIONS[$option]=1
done

option_value() {
  local wanted="$1" default_value="$2" index argument
  for ((index=0; index<${#TRAIN_ARGS[@]}; index++)); do
    argument="${TRAIN_ARGS[$index]}"
    if [[ "$argument" == "$wanted" && $((index + 1)) -lt ${#TRAIN_ARGS[@]} ]]; then
      printf '%s\n' "${TRAIN_ARGS[$((index + 1))]}"
      return
    fi
    if [[ "$argument" == "$wanted="* ]]; then
      printf '%s\n' "${argument#*=}"
      return
    fi
  done
  printf '%s\n' "$default_value"
}

has_option() {
  local wanted="$1" argument
  for argument in "${TRAIN_ARGS[@]}"; do
    [[ "$argument" == "$wanted" || "$argument" == "$wanted="* ]] && return 0
  done
  return 1
}

MIN_K="$(option_value --min-k 1)"
MAX_K="$(option_value --max-k 0)"
SIMILARITY_MODE="$(option_value --similarity-mode concatenated_cosine)"
RESUME_CHECKPOINT="$(option_value --resume-checkpoint '')"
if (( ! SKIP_TRAINING )); then
  if has_option --resume-checkpoint; then
    [[ -f "$RESUME_CHECKPOINT" ]] || {
      echo "RL resume checkpoint not found: $RESUME_CHECKPOINT" >&2
      exit 2
    }
  elif find "$MODEL_OUTPUT_DIR" -maxdepth 1 -type f -name '*.ckpt' -print -quit | grep -q .; then
    echo "Model output already contains checkpoints; use a new experiment directory:" >&2
    echo "  $MODEL_OUTPUT_DIR" >&2
    exit 2
  fi
fi

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
export TMPDIR="$TMP_DIR"
export TEMP="$TMP_DIR"
export TMP="$TMP_DIR"

METRICS_JSONL="$MODEL_OUTPUT_DIR/epoch_metrics.jsonl"
METRICS_CSV="$MODEL_OUTPUT_DIR/epoch_metrics.csv"
METRICS_PNG="$MODEL_OUTPUT_DIR/epoch_metrics.png"

TRAIN_COMMAND=(
  poetry run python "$SELECTOR_DIR/train_key_segment_selector_rl4co.py"
  --prompt-catalog-id-overrides "$PROMPT_CATALOG"
  --validation-jsonl "$VALIDATION_JSONL"
  --embedding-model "$EMBEDDING_MODEL"
  --output-dir "$MODEL_OUTPUT_DIR"
  --device cuda
  --selection-example-log "$MODEL_OUTPUT_DIR/training_selection_examples.jsonl"
  --epoch-metrics-log "$METRICS_JSONL"
  --train-error-audit-log "$MODEL_OUTPUT_DIR/train_error_audit.jsonl"
  "${TRAIN_ARGS[@]}"
)
if [[ -n "$TRAIN_JSONL" ]]; then
  TRAIN_COMMAND+=(--train-jsonl "$TRAIN_JSONL")
fi

printf '%q ' "${TRAIN_COMMAND[@]}" > "$MODEL_OUTPUT_DIR/train_command.txt"
printf '\n' >> "$MODEL_OUTPUT_DIR/train_command.txt"
if ((SKIP_TRAINING)); then
  echo "[1/4] Skipping training; reusing $MODEL_OUTPUT_DIR"
else
  echo "[1/4] Training selector"
  (cd "$VCACHE_DIR" && "${TRAIN_COMMAND[@]}")
fi

[[ -f "$METRICS_CSV" ]] || { echo "Metrics CSV was not produced: $METRICS_CSV" >&2; exit 1; }
echo "[2/4] Plotting epoch metrics"
(cd "$VCACHE_DIR" && poetry run python "$SELECTOR_DIR/plot_epoch_metrics.py" \
  --metrics-csv "$METRICS_CSV" --output "$METRICS_PNG")

LAST_CHECKPOINT="$MODEL_OUTPUT_DIR/last.ckpt"
[[ -f "$LAST_CHECKPOINT" ]] || { echo "last.ckpt not found" >&2; exit 1; }
mapfile -t BEST_CANDIDATES < <(
  find "$MODEL_OUTPUT_DIR" -maxdepth 1 -type f -name '*.ckpt' ! -name 'last.ckpt' -printf '%T@ %p\n' \
    | sort -nr | cut -d' ' -f2-
)
if ((${#BEST_CANDIDATES[@]} != 1)); then
  echo "Expected exactly one best checkpoint in $MODEL_OUTPUT_DIR, found ${#BEST_CANDIDATES[@]}" >&2
  printf '  %s\n' "${BEST_CANDIDATES[@]:-}"
  exit 1
fi
BEST_CHECKPOINT="${BEST_CANDIDATES[0]}"
printf 'best=%s\nlast=%s\n' "$BEST_CHECKPOINT" "$LAST_CHECKPOINT" > "$MODEL_OUTPUT_DIR/checkpoints_used.txt"

benchmark_checkpoint() {
  local label="$1"
  local checkpoint="$2"
  local output_dir="$BENCHMARK_OUTPUT_DIR/$label"
  local command=(
    poetry run python -m benchmarks.benchmark_ucloud
    --dataset "$BENCHMARK_DATASET"
    --embedding-model-path "$EMBEDDING_MODEL"
    --key-selector-checkpoint "$checkpoint"
    --key-selector-max-k "$MAX_K"
    --key-selector-min-k "$MIN_K"
    --selector-similarity-mode "$SIMILARITY_MODE"
    --selector-rerank-top-k 30
    --selector-audit-sample-limit 1000
    --wrong-candidate-audit-limit 1000
    --device cuda
    --cache-size 100000
    --min-observations "$BENCHMARK_MIN_OBSERVATIONS"
    --question-weight 0.7
    --delta "$BENCHMARK_DELTA"
    --seed 42
    --dialogue-id-column "$DIALOGUE_ID_COLUMN"
    --output-dir "$output_dir"
  )
  has_option --no-filter-stopwords-on-load || command+=(--selector-remove-stopwords)
  if [[ -n "$BENCHMARK_WORD_TOKENIZER" ]]; then
    command+=(--selector-word-tokenizer "$BENCHMARK_WORD_TOKENIZER")
  fi
  has_option --require-question-keyword && command+=(--selector-require-question-keyword)
  has_option --direct-concat-selected-keywords && command+=(--selector-direct-concat-keywords)
  has_option --space-concat-selected-keywords && command+=(--selector-space-concat-keywords)
  ((EXCLUDE_SAME_DIALOGUE)) && command+=(--exclude-same-dialogue-id)
  ((SHUFFLE)) && command+=(--shuffle)
  mkdir -p "$output_dir"
  printf '%q ' "${command[@]}" > "$output_dir/benchmark_command.txt"
  printf '\n' >> "$output_dir/benchmark_command.txt"
  echo "Benchmarking $label checkpoint: $checkpoint"
  (cd "$VCACHE_DIR" && "${command[@]}")
}

echo "[3/4] Benchmarking best checkpoint"
benchmark_checkpoint best "$BEST_CHECKPOINT"
echo "[4/4] Benchmarking last checkpoint"
benchmark_checkpoint last "$LAST_CHECKPOINT"

cat <<EOF
Pipeline completed.
Metrics plot: $METRICS_PNG
Best results: $BENCHMARK_OUTPUT_DIR/best
Last results: $BENCHMARK_OUTPUT_DIR/last
EOF
