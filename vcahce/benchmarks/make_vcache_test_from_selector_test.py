"""Build a vCache CSV from selector test.jsonl and the original segmented CSV."""
import argparse, csv, json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-csv", required=True)
    p.add_argument("--test-jsonl", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pair-index-column", default="pair_index")
    p.add_argument(
        "--extra-columns",
        default="dialogue_id,pair_index",
        help=(
            "Comma-separated source CSV columns to preserve in the output "
            "(default: dialogue_id,pair_index)."
        ),
    )
    args = p.parse_args()

    with open(args.source_csv, encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    by_index = {str(r.get(args.pair_index_column, "")): r for r in source}
    wanted = set()
    with open(args.test_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            # Pair files may store indices directly or inside metadata.
            stack = [obj]
            while stack:
                x = stack.pop()
                if isinstance(x, dict):
                    for k, v in x.items():
                        if k.lower() in {"pair_index", "pair_idx", "pair_index_a", "pair_index_b", "index_a", "index_b", "idx_a", "idx_b"}:
                            if isinstance(v, list): wanted.update(str(z) for z in v)
                            else: wanted.add(str(v))
                        elif isinstance(v, (dict, list)): stack.append(v)
                elif isinstance(x, list): stack.extend(x)
    selected = [r for r in source if str(r.get(args.pair_index_column, "")) in wanted]
    if not selected:
        raise SystemExit("没有从 test.jsonl 找到 pair_index；请检查 JSONL 是否保存了 pair_index 字段。")
    extra_fields = [
        name.strip()
        for name in str(args.extra_columns or "").split(",")
        if name.strip()
    ]
    source_fields = set(source[0].keys()) if source else set()
    missing_extra = [name for name in extra_fields if name not in source_fields]
    if missing_extra:
        print(
            "warning: requested extra columns missing from source CSV: "
            + ", ".join(missing_extra)
        )
    fields = []
    for name in ["prompt", "response", "ID_Set", *extra_fields]:
        if name in source_fields and name not in fields:
            fields.append(name)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in selected: w.writerow({k: r.get(k, "") for k in fields})
    print(f"source rows={len(source)}")
    print(f"test pair indexes={len(wanted)}")
    print(f"written rows={len(selected)}")
    print(f"unique ID_Set={len({r.get('ID_Set','') for r in selected})}")

if __name__ == "__main__": main()
