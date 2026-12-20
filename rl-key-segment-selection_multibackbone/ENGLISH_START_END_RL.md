# English Start/End Span Selector

## What was added

`--selector-mode start_end` enables a two-head RL selector for English prompts:

```text
shared segment encoder/contextualizer
             |
             +--> start pointer (also predicts STOP)
             |
             +--> end pointer conditioned on the selected start
```

At each step it selects a contiguous `[start, end)` word span. It can select
multiple spans and then STOP. The selected spans are expanded to their covered
word indices before the existing same-ID-set cosine/MaxSim reward is computed,
so the established positive/negative pair sampling and calibration objectives
are reused.

This is RL training and does not require manually annotated start/end labels.
Do not pass a Chinese keyword SFT checkpoint as `--selector-init-checkpoint`.

## Data preparation

The RL JSONL must still contain the existing pair fields and word-level
`segments_a` / `segments_b`. For a single-prompt English JSONL, word candidates
can be generated with:

```bash
python segment_prompts.py \
  --input english_prompts.jsonl \
  --output english_prompts_segmented.jsonl \
  --format jsonl \
  --text-column prompt \
  --segments-column segments \
  --granularity word \
  --word-tokenizer english \
  --no-section-prefix
```

The English tokenizer preserves contractions, hyphenated words, numbers and
placeholders. The benchmark automatically uses language detection when it
loads a `start_end` checkpoint.

Use an English or multilingual embedding model. A Chinese-only BGE checkpoint
is not appropriate for English reward or retrieval embeddings.

## RL training

Add the following arguments to the existing RL4CO command:

```bash
--selector-mode start_end \
--min-k 1 \
--max-k 3 \
--min-span-length 1 \
--no-allow-overlapping-spans
```

In this mode:

- `min-k` is the minimum number of intervals before STOP;
- `max-k` is the maximum number of intervals, and must be greater than zero;
- `min-span-length` is the minimum number of words in each interval;
- spans are chronological and non-overlapping by default;
- `--allow-overlapping-spans` permits overlap while requiring starts to move
  forward;
- `--require-question-keyword` is intentionally unsupported;
- selection-length/count penalties operate on the words covered by the spans;
- selected English words are joined with spaces before concatenated-cosine
  re-encoding.

Example:

```bash
CUDA_VISIBLE_DEVICES=3 poetry run python \
  train_key_segment_selector_rl4co.py \
  --train-jsonl /data1/path/english_train_pairs.jsonl \
  --validation-jsonl /data1/path/english_validation_pairs.jsonl \
  --embedding-model /data1/models/english-or-multilingual-embedding-model \
  --output-dir /data1/models/english-start-end-rl \
  --device cuda \
  --selector-mode start_end \
  --selector-architecture native_transformer \
  --hidden-dim 256 \
  --encoder-layers 2 \
  --attention-heads 4 \
  --min-k 1 \
  --max-k 3 \
  --min-span-length 1 \
  --no-allow-overlapping-spans \
  --similarity-mode concatenated_cosine \
  --dynamic-prompt-pair-sampling \
  --dynamic-anchor-draws-per-epoch 1000 \
  --reward-mode signed_similarity_plus_cal \
  --lr 1e-4 \
  --batch-size 32 \
  --epochs 2000 \
  --patience 2000 \
  --entropy-weight 0.0001 \
  --gradient-clip-val 1.0 \
  --precision 32-true \
  --num-workers 0
```

Reward settings should be tuned on validation data; the example does not claim
that one reward mode is universally optimal.

## Training plus automatic benchmark

`run_train_plot_benchmark.sh` forwards arguments following `--` to the RL
trainer. The benchmark restores `start_end` automatically from checkpoint
metadata, so the existing wrapper can be used by adding the new arguments and
removing the Chinese SFT initialization:

```bash
bash run_train_plot_benchmark.sh \
  --cuda-device 3 \
  --tmpdir /data1/tmp \
  --vcache-dir /data1/vcahce \
  --train-jsonl /data1/path/english_train_pairs.jsonl \
  --prompt-catalog /data1/path/english_prompt_catalog.jsonl \
  --validation-jsonl /data1/path/english_validation_pairs.jsonl \
  --benchmark-dataset /data1/path/english_benchmark.csv \
  --embedding-model /data1/models/english-or-multilingual-embedding-model \
  --model-output-dir /data1/models/english-start-end-rl \
  --benchmark-output-dir /data1/results/english-start-end-rl \
  -- \
  --selector-mode start_end \
  --min-k 1 \
  --max-k 3 \
  --min-span-length 1 \
  --no-allow-overlapping-spans \
  --similarity-mode concatenated_cosine \
  --dynamic-prompt-pair-sampling \
  --dynamic-anchor-draws-per-epoch 1000 \
  --lr 1e-4 \
  --batch-size 32 \
  --epochs 2000 \
  --patience 2000 \
  --entropy-weight 0.0001 \
  --gradient-clip-val 1.0 \
  --precision 32-true \
  --num-workers 0
```

## Direct benchmark use

`benchmark_ucloud.py` accepts:

```bash
--key-selector-checkpoint /path/to/best.ckpt \
--key-selector-mode auto \
--key-selector-min-k 1 \
--key-selector-max-k 3
```

`auto` is recommended. It reads `selector_config.mode` from new checkpoints
and also detects `end_key.*` weights if metadata is absent. Old checkpoints
continue to load as the original `keywords` selector.

Selection audits now include:

```json
{
  "selector_mode": "start_end",
  "selected_indices": [3, 4, 5, 6],
  "selected_keywords": ["change", "the", "billing", "address"],
  "selected_spans": [
    {"start": 3, "end": 7, "text": "change the billing address"}
  ]
}
```

## Compatibility

- Existing Chinese keyword checkpoints default to `keywords` mode.
- Existing keyword decoding and benchmark behavior are unchanged.
- Start/end checkpoints use `StartEndSegmentPointerPolicy` and cannot be loaded
  into the old single-pointer class.
- The test file `test_start_end_segment_selector.py` checks English tokenization,
  span continuity, padding safety, minimum span length and gradients through
  both endpoint heads.
