"""Plot teacher-forcing loss and validation keyword-selection metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.metrics.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No metric records found in {args.metrics}")

    epochs = [row["epoch"] for row in records]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(
        epochs,
        [row["train_loss"] for row in records],
        label="Train loss",
    )
    if all("validation_loss" in row for row in records):
        axes[0].plot(
            epochs,
            [row["validation_loss"] for row in records],
            label="Validation loss",
        )
    axes[0].set_title("Teacher-forcing loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()

    for key, label in (
        ("validation_precision", "Precision"),
        ("validation_recall", "Recall"),
        ("validation_f1", "F1"),
    ):
        axes[1].plot(epochs, [row[key] for row in records], label=label)
    axes[1].set_title("Validation keyword quality")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()

    axes[2].plot(
        epochs,
        [row["validation_exact_match"] for row in records],
        label="Exact match",
    )
    axes[2].plot(
        epochs,
        [row["validation_mean_count_error"] for row in records],
        label="Mean count error",
    )
    axes[2].set_title("Whole-set and length quality")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    for axis in axes:
        axis.grid(alpha=0.3)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
