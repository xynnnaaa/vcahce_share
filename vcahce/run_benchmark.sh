#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONDA_ENV=""
RUNTIME="auto"
DRY_RUN=0

usage() {
  cat <<'EOF'
Run the vCache benchmark on Linux.

Usage:
  ./run_benchmark.sh --dataset FILE [options]
  ./run_benchmark.sh --dataset vCache/SemBenchmarkLmArena [options]

Required:
  -d, --dataset PATH|HF_ID       CSV/Parquet path or Hugging Face dataset ID

Dataset columns:
      --prompt-column NAME       Prompt column (default: prompt)
      --response-column NAME     Precomputed response column
      --response-latency-column NAME  Optional response latency column
      --embedding-column NAME    Optional precomputed embedding column
      --id-column NAME           Optional semantic-label/group ID column
      --system-prompt-column NAME  Optional system-prompt column

Benchmark configuration:
  -m, --mode NAME[,NAME...]      Default: vcache
  -n, --max-samples N            Maximum rows to process (default: all configured)
      --delta LIST               Comma-separated error bounds (default: 0.05)
      --iterations N             Repeated runs (default: 1)
      --max-capacity N           Vector database capacity (default: 1600000)
      --embedding-model NAME     EmbeddingModel enum name (default: GTE)
      --llm-model NAME           LargeLanguageModel enum name (default: LLAMA_3_8B)
  -o, --output-dir DIR           Result directory (default: benchmarks/results)
      --checkpoint-interval N    Save interval (default: 5000)
      --force                    Re-run when result files already exist
      --always-cache             Enable the experimental always-cache behavior
      --no-progress              Disable tqdm progress output

Runtime:
      --poetry                  Force `poetry run python`
      --python PATH              Use a Python executable instead of Poetry
      --conda-env NAME           Run through `conda run -n NAME`
      --bge-device DEVICE        e.g. cuda:0 or cpu
      --inference-device DEVICE  e.g. cuda:0 or cpu
      --local-model NAME         Hugging Face model for online inference
      --local-model-dir DIR      Directory used to store local models
      --dry-run                  Print configuration without executing Python
  -h, --help                     Show this help

Modes: vcache, gptcache, splitter, iid, berkeley,
       sigmoid-probability, sigmoid-only
EOF
}

export VCACHE_MODES="${VCACHE_MODES:-vcache}"

while (($#)); do
  case "$1" in
    -d|--dataset) export VCACHE_DATASET="$2"; shift 2 ;;
    --prompt-column) export VCACHE_PROMPT_COLUMN="$2"; shift 2 ;;
    --response-column) export VCACHE_RESPONSE_COLUMN="$2"; shift 2 ;;
    --response-latency-column) export VCACHE_RESPONSE_LATENCY_COLUMN="$2"; shift 2 ;;
    --embedding-column) export VCACHE_EMBEDDING_COLUMN="$2"; shift 2 ;;
    --id-column) export VCACHE_ID_COLUMN="$2"; shift 2 ;;
    --system-prompt-column) export VCACHE_SYSTEM_PROMPT_COLUMN="$2"; shift 2 ;;
    -m|--mode) export VCACHE_MODES="$2"; shift 2 ;;
    -n|--max-samples) export VCACHE_MAX_SAMPLES="$2"; shift 2 ;;
    --delta) export VCACHE_DELTAS="$2"; shift 2 ;;
    --iterations) export VCACHE_ITERATIONS="$2"; shift 2 ;;
    --max-capacity) export VCACHE_MAX_CAPACITY="$2"; shift 2 ;;
    --embedding-model) export VCACHE_EMBEDDING_MODEL="$2"; shift 2 ;;
    --llm-model) export VCACHE_LLM_MODEL="$2"; shift 2 ;;
    -o|--output-dir) export VCACHE_OUTPUT_DIR="$2"; shift 2 ;;
    --checkpoint-interval) export VCACHE_CHECKPOINT_INTERVAL="$2"; shift 2 ;;
    --force) export VCACHE_FORCE_RERUN=1; shift ;;
    --always-cache) export ALWAYS_CACHE=1; shift ;;
    --no-progress) export VCACHE_DISABLE_PROGRESS_BAR=1; shift ;;
    --poetry) RUNTIME="poetry"; shift ;;
    --python) PYTHON_BIN="$2"; RUNTIME="python"; shift 2 ;;
    --conda-env) CONDA_ENV="$2"; RUNTIME="conda"; shift 2 ;;
    --bge-device) export BGE_DEVICE="$2"; shift 2 ;;
    --inference-device) export INFERENCE_DEVICE="$2"; shift 2 ;;
    --local-model) export LOCAL_MODEL_NAME="$2"; shift 2 ;;
    --local-model-dir) export LOCAL_MODEL_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${VCACHE_DATASET:-}" ]]; then
  echo "Error: --dataset is required." >&2
  usage >&2
  exit 2
fi

if [[ "${VCACHE_DATASET}" == *.csv || "${VCACHE_DATASET}" == *.parquet ]] && [[ ! -f "${VCACHE_DATASET}" ]]; then
  echo "Error: dataset file not found: ${VCACHE_DATASET}" >&2
  exit 2
fi

cd "$ROOT_DIR"

if [[ "$RUNTIME" == "auto" ]]; then
  if [[ -f "$ROOT_DIR/pyproject.toml" ]] && command -v poetry >/dev/null 2>&1; then
    RUNTIME="poetry"
  else
    RUNTIME="python"
  fi
fi

echo "dataset=${VCACHE_DATASET}"
echo "mode=${VCACHE_MODES}"
echo "runtime=${RUNTIME}"
echo "prompt_column=${VCACHE_PROMPT_COLUMN:-prompt}"
echo "response_column=${VCACHE_RESPONSE_COLUMN:-auto/online}"
echo "output_dir=${VCACHE_OUTPUT_DIR:-$ROOT_DIR/benchmarks/results}"

((DRY_RUN)) && exit 0

if [[ "$RUNTIME" == "poetry" ]]; then
  command -v poetry >/dev/null 2>&1 || { echo "Error: poetry was not found in PATH." >&2; exit 127; }
  if ! poetry env info --path >/dev/null 2>&1; then
    echo "Error: Poetry environment is not ready. Run: poetry install --with benchmarks" >&2
    exit 2
  fi
  exec poetry run python benchmarks/benchmark.py
fi

if [[ "$RUNTIME" == "conda" ]]; then
  command -v conda >/dev/null 2>&1 || { echo "Error: conda was not found in PATH." >&2; exit 127; }
  exec conda run --no-capture-output -n "$CONDA_ENV" "$PYTHON_BIN" benchmarks/benchmark.py
fi

command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "Error: Python executable not found: $PYTHON_BIN" >&2; exit 127; }
exec "$PYTHON_BIN" benchmarks/benchmark.py
