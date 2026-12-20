import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from segment_prompts import segment_prompt

run = Path(__file__).resolve().parent
split_dir = run.parent / "split_train10000_val200_seed42"
rng = random.Random(42)

def read_rows(split):
    with (run / f"{split}_segments.jsonl").open() as handle:
        return [json.loads(line) for line in handle]

def segment():
    from benchmarks.selector_tokenizer import STOPWORDS, PROPER_SPELLINGS
    scope = locals()
    for split in ("train", "validation"):
        rows = pq.read_table(split_dir / f"{split}.parquet", columns=[
            "dataset_name", "prompt", "ID_Set", "response_llama_3_8b"
        ]).to_pylist()
        cache = {}
        fallbacks = 0
        with (run / f"{split}_segments.jsonl").open("w") as handle:
            for index, row in enumerate(rows):
                prompt = row["prompt"]
                if prompt not in cache:
                    def candidates(tokenizer):
                        return [
                            term for term in segment_prompt(
                                prompt, granularity="word", word_tokenizer=tokenizer,
                                keep_section=False, remove_stopwords=False
                            )
                            if term.strip().casefold() not in scope["STOPWORDS"]
                            or term.strip() in scope["PROPER_SPELLINGS"]
                        ]
                    terms = candidates("spacy-noun-chunks")
                    if len(terms) < 2:
                        fallbacks += 1
                        terms = candidates("spacy")
                    if len(terms) < 2:
                        # Preserve the two-candidate budget on very short prompts.
                        terms = segment_prompt(prompt, granularity="word", word_tokenizer="spacy")
                    if len(terms) < 2:
                        raise ValueError(f"{split} row {index} cannot supply two candidates")
                    cache[prompt] = terms
                row.update(pair_index=str(index) if split == "train" else f"val_{index}", response=row["response_llama_3_8b"],
                           segments=cache[prompt])
                print(json.dumps(row, ensure_ascii=False), file=handle)
        print(f"{split}: {len(rows)} rows, {len(cache)} unique prompts, {fallbacks} short-prompt fallbacks", flush=True)

def mine(model_path):
    import torch
    from generate_heuristic_sft_labels import TextEncoder

    encoder = TextEncoder(model_path, "cuda", 256)
    for split in ("train", "validation"):
        rows = read_rows(split)
        embeddings = torch.tensor(encoder.encode([r["prompt"] for r in rows]), device="cuda")
        labels = torch.tensor([r["ID_Set"] for r in rows], device="cuda")
        task_index = {task: i for i, task in enumerate(sorted({r["dataset_name"] for r in rows}))}
        tasks = torch.tensor([task_index[r["dataset_name"]] for r in rows], device="cuda")
        hard = {}
        for start in range(0, len(rows), 256):
            end = min(start + 256, len(rows))
            eligible = (tasks[start:end, None] == tasks) & (labels[start:end, None] != labels)
            sims = (embeddings[start:end] @ embeddings.T).masked_fill(~eligible, -torch.inf)
            scores, indices = sims.topk(32)
            for row, ss, ii in zip(rows[start:end], scores.tolist(), indices.tolist()):
                hard[row["pair_index"]] = [
                    rows[j]["pair_index"] for s, j in zip(ss, ii) if s != float("-inf")
                ]
        assert all(hard.values()), f"{split}: anchor without same-task hard negatives"
        if split == "train":
            (run / "train_hard_negative_pools.json").write_text(json.dumps(hard))
        else:
            by_key = {row["pair_index"]: row for row in rows}
            id_buckets = defaultdict(list)
            for row in rows:
                id_buckets[row["ID_Set"]].append(row)
            with (run / "validation_pairs.jsonl").open("w") as handle:
                for index, a in enumerate(rows):
                    positives = [b for b in id_buckets[a["ID_Set"]] if b["prompt"] != a["prompt"]]
                    if not positives:
                        raise ValueError(f"No distinct validation positive for {a['pair_index']}")
                    positive = rng.choice(positives)
                    negative = (by_key[hard[a["pair_index"]][0]] if index % 2 == 0
                                else rng.choice([b for b in rows if b["ID_Set"] != a["ID_Set"]]))
                    for b, correct, kind in ((positive, 1, "positive"), (negative, 0, "hard" if index % 2 == 0 else "random")):
                        pair = {"correct": correct, "negative_sampling": kind}
                        for side, record in (("a", a), ("b", b)):
                            pair.update({f"segments_{side}": record["segments"], f"prompt_{side}": record["prompt"],
                                         f"id_{side}": record["ID_Set"], f"pair_index_{side}": record["pair_index"]})
                        print(json.dumps(pair, ensure_ascii=False), file=handle)
        print(f"{split}: mined same-task hard negatives for {len(hard)} anchors", flush=True)

if sys.argv[1] == "segment":
    segment()
else:
    mine(sys.argv[2])
