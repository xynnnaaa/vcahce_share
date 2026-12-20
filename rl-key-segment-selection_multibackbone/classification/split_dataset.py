import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

out = Path(__file__).resolve().parent
source = out.parent / "train.parquet"
parquet = pq.ParquetFile(source)
columns = ["dataset_name", "prompt", "response_llama_3_8b"]
metadata = parquet.read(columns=columns)
tasks, prompts, responses = [metadata[c].to_pylist() for c in columns]
keys = [(task, response.strip().casefold()) for task, response in zip(tasks, responses)]
assert all(task and label for task, label in keys)
key_to_id = {key: i for i, key in enumerate(sorted(set(keys)), start=1)}
ids = [key_to_id[key] for key in keys]
groups = defaultdict(list)
for i, prompt in enumerate(prompts):
    groups[prompt.strip()].append(i)
pools = defaultdict(list)
mixed_groups = 0
for rows in groups.values():
    row_ids = {ids[i] for i in rows}
    if len(row_ids) == 1:
        pools[ids[rows[0]]].append(rows)
    else:
        mixed_groups += 1  # Keep conflicting labels together in test.

rng = random.Random(42)
minimum = {"train": 50, "validation": 8, "test": 15}
available = {i: sum(map(len, pool)) for i, pool in pools.items()}
eligible = sorted(i for i, n in available.items() if n >= sum(minimum.values()))
weight_total = sum(available[i] for i in eligible)

def allocate(total, floor, capacity):
    quotas = {i: floor for i in eligible}
    assert sum(quotas.values()) <= total <= sum(capacity.values())
    for _ in range(total - sum(quotas.values())):
        winner = max(
            (i for i in eligible if quotas[i] < capacity[i]),
            key=lambda i: total * available[i] / weight_total - quotas[i],
        )
        quotas[winner] += 1
    return quotas

val_counts = allocate(200, minimum["validation"], {
    i: available[i] - minimum["train"] - minimum["test"] for i in eligible
})
train_counts = allocate(10000, minimum["train"], {
    i: available[i] - val_counts[i] - minimum["test"] for i in eligible
})

def take(pool, count):
    picked, remaining = [], []
    for group in pool:
        if len(group) <= count:
            picked.extend(group)
            count -= len(group)
        else:
            remaining.append(group)
    if count:
        raise ValueError(f"Could not allocate {count} remaining rows without splitting prompts")
    return picked, remaining

assignment = ["test"] * len(ids)
for i in eligible:
    pool = pools[i]
    rng.shuffle(pool)
    validation, pool = take(pool, val_counts[i])
    train, _ = take(pool, train_counts[i])
    for index in validation:
        assignment[index] = "validation"
    for index in train:
        assignment[index] = "train"

counts = {s: Counter(i for i, split in zip(ids, assignment) if split == s) for s in minimum}
assert [sum(counts[s].values()) for s in minimum] == [10000, 200, 34800]
assert counts["validation"].keys() <= counts["train"].keys() <= counts["test"].keys()
assert all(counts[s][i] >= minimum[s] for i in eligible for s in minimum)
assert all(len({assignment[i] for i in rows}) == 1 for rows in groups.values())

schema = parquet.schema_arrow.append(pa.field("ID_Set", pa.int64()))
writers = {s: pq.ParquetWriter(out / f"{s}.parquet", schema, compression="zstd") for s in minimum}
try:
    offset = 0
    for batch in parquet.iter_batches(batch_size=256):
        stop = offset + batch.num_rows
        table = pa.Table.from_batches([batch]).append_column("ID_Set", pa.array(ids[offset:stop]))
        for s, writer in writers.items():
            indices = [j for j, split in enumerate(assignment[offset:stop]) if split == s]
            if indices:
                writer.write_table(table.take(indices), row_group_size=256)
        offset = stop
finally:
    for writer in writers.values():
        writer.close()
for s in minimum:
    assert pq.ParquetFile(out / f"{s}.parquet").metadata.num_rows == sum(counts[s].values())
summary = {
    "source": str(source),
    "seed": 42,
    "label_rule": "dataset_name + stripped casefolded response_llama_3_8b",
    "minimum_rows_per_training_id_set": minimum,
    "duplicate_prompt_key": "prompt.strip()",
    "cross_label_prompt_groups_kept_in_test": mixed_groups,
    "splits": {s: {"rows": sum(c.values()), "id_sets": len(c)} for s, c in counts.items()},
    "id_sets": [
        {"ID_Set": i, "dataset_name": key[0], "normalized_response": key[1],
         **{s: counts[s][i] for s in minimum}}
        for key, i in key_to_id.items()
    ],
}
(out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary["splits"], indent=2), flush=True)
