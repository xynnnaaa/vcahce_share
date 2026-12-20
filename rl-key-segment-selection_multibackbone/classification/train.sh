#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
stage=$1
case "$stage" in labels|sft|selector|joint) ;; *) exit 2;; esac
exec 8>"$run/$stage.lock"
flock -n 8 || exit 1
test ! -e "$run/$stage.done" || { echo "Already finished $stage"; exit 0; }
exec > >(tee -a "$run/$stage.log") 2>&1
stem=specificity_labeled
if [[ "${LABELS:-bce}" == mr ]]; then stem=heuristic_mr_labeled; fi
train="$run/train_${stem}.jsonl"
val="$run/validation_${stem}.jsonl"
if [[ $stage == labels ]]; then
 for f in train_segments.jsonl validation_segments.jsonl validation_pairs_unique.jsonl train_hard_negative_pools.json; do
  test -s "$shared/$f"
  if [[ ! -e "$run/$f" ]]; then cp "$shared/$f" "$run/$f"; fi
 done
 cp "$kit/train_rl_hard.py" "$run/"
elif [[ $stage == sft ]]; then test -s "$run/labels.done"
else test -s "$run/sft.done"; test -s "$run/sft/best_validation_reward.ckpt"; fi
set -x
case "$stage" in
labels)
if [[ "${LABELS:-bce}" == mr ]]; then
for split in validation train; do
  "$py" "$code/generate_heuristic_sft_labels.py" \
    --input "$run/${split}_segments.jsonl" --output "$run/${split}_heuristic_mr_labeled.jsonl" \
    --audit "$run/${split}_heuristic_mr_audit.json" --history-output "$run/${split}_heuristic_mr_history.jsonl" \
    --embedding-model "$embed" --device cuda --embedding-batch-size 256 \
    --min-keywords 2 --max-keywords 4 --lambda-repulsion 0.0025 --mu-sparsity 0.01 \
    --initialization existing --search-scope coordinate --max-coordinate-sweeps 3 \
    --local-search add-drop-swap --restarts 1 --max-forward-steps 0 --max-local-steps 0 --separator space --seed 42
done
else
"$py" "$code/generate_specificity_labels.py" --embedding-model "$embed" \
  --input "$run/validation_segments.jsonl" --output "$val" \
  --device cuda --batch-size 256 \
  --similarity-mode "$mode" --eta "$eta" --min-keywords 2 --max-keywords 4 --seed 42
"$py" "$code/generate_specificity_labels.py" --embedding-model "$embed" \
  --input "$run/train_segments.jsonl" --output "$train" \
  --pools "$run/train_hard_negative_pools.json" --device cuda --batch-size 256 \
  --similarity-mode "$mode" --eta "$eta" --min-keywords 2 --max-keywords 4 --seed 42

"$py" - "$run" <<'PY'
import sys,json
from pathlib import Path
root=Path(sys.argv[1])
seen=set()
for split,n in [('train',10000),('validation',200)]:
    rows=list(map(json.loads,open(root/f'{split}_specificity_labeled.jsonl')))
    assert len(rows)==n
    for row in rows:
        idx=(split,str(row['pair_index']))
        assert idx not in seen
        seen.add(idx)
        words=row['llm_prompt_keywords']
        assert 2<=len(words)<=4 and len({x.strip().casefold() for x in words})==len(words)
        assert words==[row['segments'][j] for j in row['llm_prompt_keyword_indices']]
    print(split,len(rows),'mean K',sum(len(row['llm_prompt_keywords']) for row in rows)/n)
PY


fi
;;
sft)


"$py" "$code/train_key_segment_selector_teacher_forcing.py" \
  --train-jsonl "$train" --validation-jsonl "$val" \
  --validation-reward-pairs "$run/validation_pairs_unique.jsonl" --similarity-mode "$mode" --reward-min-k 2 --reward-concat space \
  --label-field llm_prompt_keyword_indices --embedding-model "$embed" --output-dir "$run/sft" \
  --device cuda --epochs 200 --batch-size 32 --embedding-batch-size 256 --lr 1e-5 --weight-decay 1e-4 \
  --gradient-clip 1 --hidden-dim 256 --encoder-layers 2 --attention-heads 4 --max-k 4 --patience 200 --seed 42
ckpt="$run/sft/best_validation_reward.ckpt"
test -s "$ckpt"


;;
selector)

ckpt="$run/sft/best_validation_reward.ckpt"
test -s "$ckpt"
"$py" "$run/train_rl_hard.py" \
  --prompt-catalog-id-overrides "$train" \
  --validation-jsonl "$run/validation_pairs_unique.jsonl" --embedding-model "$embed" \
  --output-dir "$run/rl" --device cuda --selector-init-checkpoint "$ckpt" \
  --selector-mode keywords --selector-architecture native_transformer --hidden-dim 256 --encoder-layers 2 --attention-heads 4 \
  --lr 1e-5 --gradient-clip-val 1 --precision 32-true --batch-size 16 --entropy-weight 0.0001 \
  --min-k 2 --max-k 4 --epochs 2000 --patience 2000 --seed 42 \
  --selection-length-penalty 0 --generic-word-penalty 0 --selection-count-target-ratio 0 \
  --early-stop-penalty 0 --no-filter-stopwords-on-load --similarity-mode "$mode" \
  --space-concat-selected-keywords --dynamic-prompt-pair-sampling --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 --max-segments-per-prompt 300


;;
joint)
"$py" ../rl-key-segment-selection_multibackbone/train_generation_augmented_selector_rl.py \
  --selector-init-checkpoint "$run/sft/best_validation_reward.ckpt" \
  --prompt-catalog-id-overrides "$train" \
  --validation-jsonl "$run/validation_pairs_unique.jsonl" \
  --embedding-model "$embed" \
  --summary-model "$bart" \
  --summary-max-new-tokens 32 \
  --summary-lr 1e-6 \
  --summary-kl-weight 0.02 \
  --summary-repeat-weight 0.1 \
  --no-validation-comparisons \
  --output-dir "$run/joint" \
  --device cuda \
  --precision bf16-mixed \
  --selector-mode keywords \
  --selector-architecture native_transformer \
  --hidden-dim 256 \
  --encoder-layers 2 \
  --attention-heads 4 \
  --batch-size 4 \
  --lr 1e-5 \
  --gradient-clip-val 1 \
  --entropy-weight 0.0001 \
  --min-k 2 \
  --max-k 4 \
  --epochs 2000 \
  --patience 2000 \
  --seed 42 \
  --no-filter-stopwords-on-load \
  --similarity-mode "$mode" \
  --space-concat-selected-keywords \
  --dynamic-prompt-pair-sampling \
  --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 \
  --max-segments-per-prompt 300 \
  --hard-negative-sampling \
  --hard-negative-mode full_prompt \
  --hard-negative-ratio 0.5 \
  --hard-negative-top-k 32 \
  --hard-negative-pools "$run/train_hard_negative_pools.json" \
  --selection-length-penalty 0 \
  --generic-word-penalty 0 \
  --selection-count-target-ratio 0 \
  --early-stop-penalty 0
;;
esac
date -Is > "$run/$1.done"
