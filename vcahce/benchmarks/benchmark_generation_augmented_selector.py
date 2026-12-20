"""Run the existing cache benchmark with a joint selection-and-summary checkpoint."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks import benchmark_ucloud


class GenerationAugmentedEmbeddingEngine(benchmark_ucloud.KeySegmentSelectorEmbeddingEngine):
    def __init__(self, inner_engine, checkpoint_path, **kwargs):
        from generation_augmented_selector import SummaryPolicy, combine_key
        from train_generation_augmented_selector_rl import GenerationAugmentedPolicy, JointREINFORCE

        # Older checkpoints refer to classes from the training script's __main__.
        with patch.dict(vars(sys.modules["__main__"]), {
            "GenerationAugmentedPolicy": GenerationAugmentedPolicy,
            "JointREINFORCE": JointREINFORCE,
        }):
            super().__init__(inner_engine, checkpoint_path, **kwargs)
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", mmap=True, weights_only=False
            )
        config = checkpoint.get("summary_config")
        if config is None:
            raise ValueError("Expected a generation-augmented selector checkpoint")
        prefix = "policy.summary_policy."
        self._summary_policy = SummaryPolicy(
            config["model"], config["max_new_tokens"], pretrained=False
        )
        self._summary_policy.load_state_dict({
            name.removeprefix(prefix): value
            for name, value in checkpoint["state_dict"].items() if name.startswith(prefix)
        })
        self._summary_policy.to(self._device).eval()
        self._combine_key = combine_key

    @torch.no_grad()
    def _select_keywords(self, key):
        super()._select_keywords(key)
        summaries, _ = self._summary_policy([key], sample=False)
        details = self._selected_keywords[key]
        details["generated_summary"] = summaries[0]
        # Keep a readable audit string. MaxSim scores the summary separately.
        details["selected_text"] = self._combine_key(details["selected_text"], summaries[0])

    def display_selected_text(self, details):
        return details.get("selected_text", "")


def main():
    if not any(arg in {"-h", "--help", "--key-selector-checkpoint"}
               or arg.startswith("--key-selector-checkpoint=") for arg in sys.argv[1:]):
        raise SystemExit("Pass a joint checkpoint via --key-selector-checkpoint")
    if any(arg.split("=")[0] == "--key-generator-model" for arg in sys.argv[1:]):
        raise SystemExit("Use --key-selector-checkpoint for joint inference")
    source_dir = Path(__file__).resolve().parents[2] / "rl-key-segment-selection_multibackbone"
    sys.path.insert(0, str(source_dir))
    os.environ["KEY_SELECTOR_SOURCE_DIR"] = str(source_dir)
    os.environ["KEY_SELECTOR_LONG_CANDIDATES"] = "1"
    with patch.object(
        benchmark_ucloud, "KeySegmentSelectorEmbeddingEngine", GenerationAugmentedEmbeddingEngine
    ):
        benchmark_ucloud.main()


if __name__ == "__main__":
    main()
