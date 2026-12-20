set -euo pipefail
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$kit/../.." && pwd)
code="$repo/rl-key-segment-selection_multibackbone"
vc="$repo/vcahce"
data=${DATA_ROOT:-/data1/zhengzishan/SemBenchmarkClassification}
split="$data/split_train10000_val200_seed42"
shared="$data/prepared"
embed=${BGE:-/data1/zhengzishan/models/bge-base-en-v1.5}
if [[ -z "${BGE:-}" && ! -d "$embed" && -d /data2/zhengzishan/models/bge-base-en-v1.5 ]]; then
  embed=/data2/zhengzishan/models/bge-base-en-v1.5
fi
bart=${BART:-/data1/zhengzishan/models/distilbart-cnn-12-6}
mode=${MODE:-concatenated_cosine}
eta=${ETA:-0.003}
case "$mode" in maxsim|concatenated_cosine) ;; *) exit 2;; esac
run="$data/runs/${mode}_eta${eta}"
if [[ "${LABELS:-bce}" == mr ]]; then
 [[ "$mode" == concatenated_cosine ]] || exit 2
 run="$data/runs/mr"
elif [[ "${LABELS:-bce}" != bce ]]; then exit 2; fi
mkdir -p "$run/runtime" "$run/mpl"
export TMPDIR="$run/runtime" TEMP="$run/runtime" TMP="$run/runtime" MPLCONFIGDIR="$run/mpl"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export KEY_SELECTOR_SOURCE_DIR="$code" KEY_SELECTOR_LONG_CANDIDATES=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$vc"
py=${PYTHON:-$vc/.venv/bin/python}
if [[ ! -x "$py" ]]; then py=$(poetry env info --executable); fi
export PYTHONPATH="$vc:$code${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
