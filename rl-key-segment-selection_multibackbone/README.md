# Learned Key-Segment Selection

This is the selection counterpart of MVR-Cache's learned segmentation code. The input prompts are
assumed to have already been split into segments. A shared Pointer Network selects `k` segments from
each prompt without replacement. The selected segments are restored to their original order, joined
with newlines, re-encoded by the frozen BGE model, and compared using direct cosine similarity. The
discrete selection policy is trained with REINFORCE and a greedy self-critical baseline; a sigmoid
calibrator is trained with BCE.

## Segment raw prompts first

`segment_prompts.py` performs dialogue-aware Chinese lexical word segmentation with `jieba` before
pair construction. It preserves every CSV column and adds a JSON-array `segments` column. Install
the tokenizer once with `pip install jieba` (or add `jieba` to the project environment):

```bash
python segment_prompts.py \
  --input /data/ucloud.csv \
  --output /data/ucloud_segmented.csv \
  --format csv \
  --text-column prompt \
  --segments-column segments \
  --granularity word \
  --word-tokenizer jieba
```

JSONL is supported with `--format jsonl`. By default it emits lexical words, retains
`[历史]`/`[当前问题]`, removes punctuation-only tokens and speaker labels, and preserves placeholders
such as `[TOKEN]` and `[IP]`. Use `--keep-speaker` if speaker identity should remain in each word.
The former clause baseline remains available through `--granularity clause`.

## Input

Training, validation, and test files use JSONL. One line is one labeled prompt pair:

```json
{"segments_a":["我被多扣了88元","能不能退款","现在让我重新支付"],"segments_b":["我要申请退款"],"correct":1,"id_a":1,"id_b":1}
{"segments_a":["美国手机短信","网站是什么"],"segments_b":["国内网站无法访问"],"correct":0,"id_a":2,"id_b":3}
```

`correct=1` means that the two prompts can reuse the same cached response; `correct=0` means they
cannot. Additional fields are preserved in `selected_segments.jsonl` for auditing.

## Train

Run from this directory:

```bash
CUDA_VISIBLE_DEVICES=1 python train_key_segment_selector.py \
  --train-jsonl /data/train_segments.jsonl \
  --validation-jsonl /data/validation_segments.jsonl \
  --test-jsonl /data/test_segments.jsonl \
  --embedding-model /data2/zhengzishan/models/bge-base-zh-v1.5 \
  --output-dir /data2/zhengzishan/models/ucloud-key-segment-selector \
  --device cuda \
  --k 2 \
  --epochs 100 \
  --batch-size 16 \
  --lr 1e-4 \
  --patience 10 \
  --seed 42
```

Outputs:

- `best_validation_reward.ckpt`: recommended model for testing.
- `lowest_train_loss.ckpt`: model with the lowest training objective, mainly for overfitting checks.
- `last.ckpt`: latest epoch, suitable for manual resumption support later.
- `metrics.jsonl`: per-epoch metrics.
- `selected_segments.jsonl`: greedy selections and predictions on test (or validation when no test is supplied).

The BGE encoder is frozen. Only the segment selector and two calibration parameters are updated.
MaxSim is not used by this selector.

The selector uses variable-length selection. It always selects at least one word, can stop after any
step, and never selects the final remaining word. Use `--max-k 0` (the default) for no artificial
upper bound beyond `candidate_count - 1`; use a positive `--max-k` only to cap computation.

## Create Splits and Pairs

The segmented CSV is converted into labeled pair JSONL files by `split_segmented_pairs.py`. The split
is performed at `ID_Set` level, preventing the same ID_Set from appearing in train and test:

```bash
python split_segmented_pairs.py \
  --input /data1/zhengzishan/semcache/ucloud/ucloud_v9_word_segmented.csv \
  --output-dir /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9 \
  --train-ratio 0.8 \
  --validation-ratio 0.1 \
  --test-ratio 0.1 \
  --negative-per-positive 1 \
  --seed 42
```

It produces `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `split_report.json`. A positive pair
comes from two rows with the same ID_Set; a negative pair comes from different ID_Sets.

## Plot Training Curves

```bash
python plot_metrics.py \
  --metrics /data2/zhengzishan/models/ucloud-key-selector-v9/metrics.jsonl \
  --output /data2/zhengzishan/models/ucloud-key-selector-v9/reward_curve.png
```

For live curves during training, install TensorBoard and start it in another terminal:

```bash
pip install tensorboard
tensorboard --logdir /data2/zhengzishan/models/ucloud-key-selector-v9-variable/tensorboard --bind_all
```

Then open `http://服务器地址:6006`. The training script writes the current epoch immediately, so
the Scalars page updates while training continues. You can set a different directory with
`--tensorboard-dir`.
