# Semantic caching with KeySelector and vCache

This guide runs **SemBenchmarkClassification** with either KeySelector alone or KeySelector plus a DistilBART summary. Both models use the same supervised warm-up (SFT) and then train independently with reinforcement learning (RL).

## 1. Prepare the data

Start at the repository root in Bash. Use the Poetry environment in `vcahce/` with CUDA and the spaCy `en_core_web_sm` model installed. Run the remaining commands in the same shell.

```bash
cd rl-key-segment-selection_multibackbone/classification
export DATA_ROOT=/data1/zhengzishan/SemBenchmarkClassification
export GPU=0

# Skip model downloads if the weights are already available.
bash models.sh
bash prepare.sh download
if [[ -f "$DATA_ROOT/split_train10000_val200_seed42/train.parquet" ]]; then
  bash prepare.sh verify
else
  bash prepare.sh split
fi
bash prepare.sh segment
bash prepare.sh reference
```

The split contains 10,000 training, 200 validation and 34,800 test prompts. Both split commands export `test_idset_only.parquet` for evaluation. The `reference` step restores the original hard-negative pools and 400 validation pairs. To mine them again from full prompts, use `bash prepare.sh mine` in its place.

## 2. Train

Generate pseudo-labels with the BCE objective and length reward, then train the selector to predict 2–4 keywords. Both RL branches start from `sft/best_validation_reward.ckpt`. Run either branch or both.

```bash
export LABELS=bce MODE=concatenated_cosine ETA=0.003
bash train.sh labels && bash train.sh sft
bash train.sh selector   # KeySelector only
bash train.sh joint      # KeySelector + DistilBART
```

The default run directory is `$DATA_ROOT/runs/concatenated_cosine_eta0.003/`. The two branches save `rl/best.ckpt` and `joint/best.ckpt`, respectively. Each stage writes a log and skips completed work marked by a `.done` file.

## 3. Evaluate with vCache

Base uses full-prompt BGE embeddings. The trained models retrieve 30 candidates using the full prompt, rerank them using the extracted representation, and pass the highest-ranked candidate to vCache for a reuse decision.

```bash
# Each entry is min_observations:delta.
export GRID='6:0.01 6:0.03 6:0.05 6:0.07 6:0.08'
bash test.sh base
bash test.sh selector    # requires rl/best.ckpt
bash test.sh joint       # requires joint/best.ckpt
```

Each command prints its output directory. Look for `results_*.json` under `$DATA_ROOT/base/` or the run's `test_selector/` and `test_joint/` directories. In `hit_classification_summary`, **hit rate** is the fraction of queries served from cache. **Hit accuracy** is the fraction of hits with matching `ID_Set` values.


See the [reproduction guide](rl-key-segment-selection_multibackbone/classification/AGENT_HANDOFF_CLASSIFICATION.md) for model paths, environment versions, the older MR objective and full command-line arguments.
