from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    args = parser.parse_args()
    path = Path(args.catalog)
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("id_set", ""))
        counts[key] = counts.get(key, 0) + 1
    for row in rows:
        count = counts[str(row.get("id_set", ""))]
        row["eligible_as_anchor"] = count > 1
        row["id_set_prompt_count"] = count
        row["positive_pool_size"] = max(0, count - 1)
        row["negative_pool_size"] = len(rows) - count if count > 1 else 0
        row["anchor_exclusion_reason"] = (
            "" if count > 1 else "no_positive_partner_after_filtering"
        )
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"rows={len(rows)} id_sets={len(counts)}")


if __name__ == "__main__":
    main()
