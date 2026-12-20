#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
dataset="$split/test_idset_only.parquet"
test -s "$dataset"
module=benchmarks.benchmark_ucloud
case "$1" in
 base) flags=(--joint-question-history-embedding); dest="$data/base";;
 selector|joint)
 if [[ $1 == joint ]]; then
  module=benchmarks.benchmark_generation_augmented_selector
  ckpt="$run/joint/best.ckpt"
 else ckpt="$run/rl/best.ckpt"; fi
 test -s "$ckpt"
 flags=(--key-selector-checkpoint "$ckpt"
  --key-selector-min-k 2 --key-selector-max-k 4
  --selector-filter-profile classification --selector-word-tokenizer spacy-noun-chunks
  --selector-space-concat-keywords --selector-similarity-mode "$mode"
  --selector-rerank-top-k 30 --selector-audit-sample-limit 1000)
 dest="$run/test_$1";;
 *) exit 2;;
esac
mkdir -p "$dest"
out=$(mktemp -d "$dest/eval_XXXXXX")
echo "Output: $out"
for spec in ${GRID:-6:0.03 6:0.04 6:0.05 6:0.06 6:0.08}; do
 ob=${spec%:*}
 delta=${spec#*:}
 dir="$out/ob${ob}_delta${delta}"
 mkdir "$dir"
 cmd=("$py" -m "$module" --dataset "$dataset" --embedding-model-path "$embed"
   "${flags[@]}" --wrong-candidate-audit-limit 1000 --device cuda --cache-size 100000
   --min-observations "$ob" --question-weight 0.7 --delta "$delta"
   --seed 42 --shuffle --output-dir "$dir")
 printf '%q ' "${cmd[@]}" > "$dir/benchmark_command.txt"
 "${cmd[@]}" 2>&1 | tee "$dir.log"
done
