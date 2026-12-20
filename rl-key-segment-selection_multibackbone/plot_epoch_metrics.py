from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "").strip()
    return float(value) if value and value.lower() != "none" else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot train/validation epoch metrics.")
    parser.add_argument("--metrics-csv", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install matplotlib to plot epoch metrics") from exc

    with Path(args.metrics_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_phase: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_phase[row["phase"]].append(row)
    for values in by_phase.values():
        values.sort(key=lambda row: int(row["epoch"]))

    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    for phase, values in sorted(by_phase.items()):
        epochs = [int(row["epoch"]) for row in values]
        axes[0].plot(epochs, [number(row, "accuracy") for row in values], label=phase)
        axes[0].plot(
            epochs,
            [number(row, "accuracy_oracle_threshold_upper_bound") for row in values],
            linestyle="--",
            label=f"{phase} oracle",
        )
        axes[1].plot(epochs, [number(row, "reward") for row in values], label=phase)
        axes[1].plot(
            epochs,
            [number(row, "reward_theoretical_upper_bound") for row in values],
            linestyle="--",
            label=f"{phase} upper",
        )
        axes[2].plot(epochs, [number(row, "loss") for row in values], label=f"{phase} loss")
        axes[2].plot(epochs, [number(row, "bce") for row in values], label=f"{phase} BCE")
        axes[2].plot(
            epochs,
            [number(row, "bce_theoretical_lower_bound") for row in values],
            linestyle="--",
            label=f"{phase} BCE lower",
        )

    axes[0].set_title("Accuracy by checkpoint epoch")
    axes[0].set_ylim(0.0, 1.02)
    axes[1].set_title("Reward")
    axes[2].set_title("Loss")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    print(f"output={output}")


if __name__ == "__main__":
    main()
