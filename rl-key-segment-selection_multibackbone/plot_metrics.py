"""Plot epoch-level metrics written by train_key_segment_selector.py."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", required=True, help="Path to metrics.jsonl")
    p.add_argument("--output", help="PNG path; defaults to metrics directory/reward_curve.png")
    args = p.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install matplotlib first: pip install matplotlib") from exc
    rows = [json.loads(line) for line in Path(args.metrics).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("No metric rows found")
    epochs = [r["epoch"] for r in rows]
    output = Path(args.output) if args.output else Path(args.metrics).with_name("reward_curve.png")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="train loss", color="#2563eb")
    axes[0].set_title("Training objective"); axes[0].set_xlabel("epoch"); axes[0].grid(alpha=.25)
    axes[1].plot(epochs, [r["val_reward"] for r in rows], label="validation reward", color="#16a34a")
    axes[1].set_title("Validation reward"); axes[1].set_xlabel("epoch"); axes[1].grid(alpha=.25)
    axes[2].plot(epochs, [r["val_bce"] for r in rows], label="val BCE", color="#dc2626")
    axes[2].plot(epochs, [r["val_accuracy"] for r in rows], label="val accuracy", color="#9333ea")
    axes[2].set_title("Validation quality"); axes[2].set_xlabel("epoch"); axes[2].legend(); axes[2].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(output, dpi=160); plt.close(fig)
    print(f"Saved plot: {output}")

if __name__ == "__main__":
    main()
