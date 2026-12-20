#!/usr/bin/env python3
"""Joint RL for a keyword selector and a pretrained summary policy."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import re
import sys
from statistics import mean
from unittest.mock import patch

import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

import train_key_segment_selector_rl4co as selector_training
from KeySegmentPolicy import KeySegmentRL4COPolicy
from KeySegmentREINFORCE import KeySegmentREINFORCE
from generation_augmented_selector import DEFAULT_SUMMARY_MODEL, SummaryPolicy, combine_key


def repeated_trigram_fraction(text):
    words = re.findall(r"\w+", text.casefold())
    triples = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(triples)) / len(triples) if triples else 0.0


class JointReward:
    """Delegate selector settings to the existing environment and score combined keys."""

    def __init__(self, env, summary_policy, sample: bool, reference=None):
        self.env = env
        self.summary_policy = summary_policy
        self.sample = sample
        self.log_likelihood = None
        self.reference = reference

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_reward(self, td, actions):
        rows = self.env._batch_rows(td)
        prompts = [
            (row.metadata or {}).get(f"prompt_{side}")
            for side in ("a", "b") for row in rows
        ]
        if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
            raise ValueError("Joint RL requires the full prompt_a and prompt_b for each pair")

        summaries, log_likelihood, self.kl = self.summary_policy.rollout(
            prompts, sample=self.sample, reference=self.reference
        )
        repetition = actions.new_tensor(
            [repeated_trigram_fraction(text) for text in summaries], dtype=torch.float32
        )
        left, right = repetition.split(len(rows))
        self.repetition = (left + right) / 2
        if log_likelihood is not None:
            left, right = log_likelihood.split(len(rows))
            self.log_likelihood = left + right
        selections = [
            self.env.selected_text(row, action, side)
            for side in ("a", "b") for row, action in zip(rows, actions)
        ]
        self.outputs = (prompts, selections, summaries)
        with torch.no_grad():
            if self.env.similarity_mode == "maxsim":
                return self.env._maxsim_reward(td, actions, summaries)
            keys = [combine_key(selection, summary) for selection, summary in zip(selections, summaries)]
            left, right = self.env.encoder.encode_flat(keys, self.env.compute_device).split(len(rows))
            return (left * right).sum(dim=-1)


class GenerationAugmentedPolicy(KeySegmentRL4COPolicy):
    def __init__(self, *args, summary_model, summary_max_new_tokens, resume=False,
                 reference_kl_weight=0.02, **kwargs):
        super().__init__(*args, **kwargs)
        self.summary_model = summary_model
        self.summary_policy = SummaryPolicy(
            summary_model, summary_max_new_tokens, pretrained=not resume
        )
        self.reference = None
        from transformers import AutoModelForSeq2SeqLM

        self.reference = AutoModelForSeq2SeqLM.from_pretrained(summary_model)
        self.reference.requires_grad_(False).eval()
        self.reference_kl_weight = reference_kl_weight

    def forward(self, td, env=None, phase="train", select_best=False, **kwargs):
        sample = phase == "train" and not select_best and kwargs.get("decode_type") != "greedy"
        reference = self.reference if sample and self.reference_kl_weight else None
        joint_env = JointReward(env, self.summary_policy, sample, reference)
        output = super().forward(td, joint_env, phase, select_best, **kwargs)
        if joint_env.log_likelihood is not None:
            output["log_likelihood"] = output["log_likelihood"] + joint_env.log_likelihood
        output["summary_kl"] = joint_env.kl
        output["summary_repetition"] = joint_env.repetition
        if phase == "val":
            output["summary_outputs"] = joint_env.outputs
        return output


class JointREINFORCE(KeySegmentREINFORCE):
    def __init__(self, *args, joint_options, run_patience=None,
                 validation_comparisons=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.joint_options = joint_options
        self.run_patience = run_patience
        self.validation_comparisons = validation_comparisons
        self.summary_quality_ok = False
        self.frozen_summaries = {}
        self.comparison_rows = []

    def configure_optimizers(self, parameters=None):
        summary = list(self.policy.summary_policy.parameters())
        summary_ids = {id(parameter) for parameter in summary}
        other = [
            parameter for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in summary_ids
        ]
        return super().configure_optimizers([
            {"params": other},
            {"params": summary, "lr": self.joint_options["summary_lr"]},
        ])

    def _shape_reward(self, td, policy_out, env=None):
        reward, bce, shortfall, contrastive = super()._shape_reward(td, policy_out, env)
        repetition = policy_out.get("summary_repetition")
        if repetition is not None:
            reward = reward - self.joint_options["summary_repeat_weight"] * repetition.reshape_as(reward)
        return reward, bce, shortfall, contrastive

    def calculate_loss(self, td, batch, policy_out, reward=None, log_likelihood=None):
        out = super().calculate_loss(td, batch, policy_out, reward, log_likelihood)
        kl = policy_out.get("summary_kl")
        if kl is not None:
            out["loss"] = out["loss"] + self.joint_options["summary_kl_weight"] * kl
            self.log("train/summary_kl", kl.detach(), on_step=False, on_epoch=True)
        return out

    @torch.no_grad()
    def audit_summaries(self, epoch):
        prompts = {}
        for row in self.val_env.generator.rows:
            for side in ("a", "b"):
                metadata = row.metadata or {}
                prompt = metadata[f"prompt_{side}"]
                prompts.setdefault(prompt, metadata.get(f"id_{side}"))
        sample = random.Random(42).sample(
            list(prompts), min(len(prompts), self.joint_options["summary_audit_size"])
        )
        summaries = []
        for start in range(0, len(sample), 4):
            batch, _ = self.policy.summary_policy(sample[start:start + 4], sample=False)
            summaries.extend(batch)
        normalized = [" ".join(re.findall(r"\w+", text.casefold())) for text in summaries]
        repetition = [repeated_trigram_fraction(text) for text in summaries]
        count = len(sample)
        common_fraction = max(Counter(normalized).values()) / count
        repeated_fraction = sum(value >= 0.5 for value in repetition) / count
        empty_fraction = sum(not text for text in normalized) / count
        self.summary_quality_ok = (
            max(common_fraction, repeated_fraction, empty_fraction)
            <= self.joint_options["summary_max_collapse_fraction"]
        )
        record = {
            "epoch": epoch, "common_fraction": common_fraction,
            "heavily_repeated_fraction": repeated_fraction, "empty_fraction": empty_fraction,
            "mean_words": sum(len(text.split()) for text in normalized) / count,
            "eligible_for_best": self.summary_quality_ok,
            "samples": [
                {"id_set": prompts[prompt], "prompt": prompt, "summary": summary,
                 "repeated_trigram_fraction": repeat}
                for prompt, summary, repeat in zip(sample, summaries, repetition)
            ],
        }
        with self.epoch_metrics_log_path.with_name("summary_audit.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def on_train_start(self):
        super().on_train_start()
        if self.run_patience is not None:
            for callback in self.trainer.callbacks:
                if isinstance(callback, EarlyStopping):
                    callback.patience = self.run_patience
        if self.current_epoch == 0 and self.global_step == 0:
            self.audit_summaries(0)

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if not self.trainer.sanity_checking:
            self.audit_summaries(self.current_epoch + 1)
            if self.validation_comparisons:
                self.write_comparison()

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self.comparison_rows.clear()

    @torch.no_grad()
    def _collect_epoch_classification(self, td, policy_out, env, phase):
        super()._collect_epoch_classification(td, policy_out, env, phase)
        if not self.validation_comparisons or phase != "val" or self.trainer.sanity_checking:
            return
        prompts, selections, summaries = policy_out["summary_outputs"]
        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.frozen_summaries))
        if missing:
            frozen, _, _ = self.policy.summary_policy.rollout(
                missing, sample=False, generation_model=self.policy.reference
            )
            self.frozen_summaries.update(zip(missing, frozen))
        fixed = [self.frozen_summaries[prompt] for prompt in prompts]
        fixed_keys = [combine_key(selection, summary) for selection, summary in zip(selections, fixed)]
        count = len(prompts) // 2

        def similarities(keys, extra=None):
            if env.similarity_mode == "maxsim":
                return env._maxsim_reward(td, policy_out["actions"], extra).tolist()
            left, right = env.encoder.encode_flat(keys, env.compute_device).split(count)
            return (left * right).sum(dim=-1).tolist()

        scores = {
            "selector_only": similarities(selections),
            "frozen_summary": similarities(fixed_keys, fixed),
            "joint_summary": policy_out["reward"].detach().reshape(-1).tolist(),
        }
        for index, row in enumerate(self._rows_for_td(td, env)):
            metadata = row.metadata or {}
            record = {"same_id_set": int(row.correct),
                      "similarities": {name: values[index] for name, values in scores.items()}}
            for side, offset in (("a", index), ("b", index + count)):
                record[side] = {
                    "id_set": metadata.get(f"id_{side}"),
                    "prompt": prompts[offset],
                    "selected_text": selections[offset],
                    "frozen_summary": fixed[offset],
                    "joint_summary": summaries[offset],
                }
            self.comparison_rows.append(record)

    def write_comparison(self):
        if not self.comparison_rows:
            return
        epoch = self.current_epoch + 1
        directory = self.epoch_metrics_log_path.parent / "validation_comparisons"
        directory.mkdir(parents=True, exist_ok=True)
        scores = {}
        for name in self.comparison_rows[0]["similarities"]:
            positive, negative = [], []
            for row in self.comparison_rows:
                target = positive if row["same_id_set"] else negative
                target.append(row["similarities"][name])
            scores[name] = {
                "positive_mean": mean(positive) if positive else None,
                "negative_mean": mean(negative) if negative else None,
                "mean_gap": mean(positive) - mean(negative) if positive and negative else None,
                "auroc": (
                    sum((a > b) + 0.5 * (a == b) for a in positive for b in negative)
                    / (len(positive) * len(negative)) if positive and negative else None
                ),
            }
        raw_path = directory / f"epoch_{epoch:04d}.jsonl"
        temp_path = raw_path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            for row in self.comparison_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp_path.replace(raw_path)
        with (directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch": epoch, "pairs": len(self.comparison_rows), "scores": scores}) + "\n")

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["summary_config"] = {
            "model": self.policy.summary_model,
            "max_new_tokens": self.policy.summary_policy.max_new_tokens,
        }
        checkpoint["similarity_mode"] = self.env.similarity_mode
        checkpoint["joint_options"] = dict(self.joint_options)
        checkpoint["selected_text_separator"] = self.env.selected_text_separator
        # Lightning can infer policy from the subclass constructor even though
        # the base trainer excludes it. Persist state, not duplicated modules.
        for key in ("policy", "env", "val_env", "test_env"):
            checkpoint.get("hyper_parameters", {}).pop(key, None)
        for key in list(checkpoint["state_dict"]):
            if key.startswith("policy.reference."):
                del checkpoint["state_dict"][key]

    def on_load_checkpoint(self, checkpoint):
        expected = {
            "model": self.policy.summary_model,
            "max_new_tokens": self.policy.summary_policy.max_new_tokens,
        }
        if checkpoint.get("summary_config") != expected:
            raise ValueError("Resume checkpoint must match the joint summary configuration")
        if checkpoint.get("similarity_mode", "concatenated_cosine") != self.env.similarity_mode:
            raise ValueError("Resume checkpoint similarity mode mismatch")
        if checkpoint.get("joint_options") != self.joint_options:
            raise ValueError("Resume checkpoint must match the joint training options")
        super().on_load_checkpoint(checkpoint)


class QualityGatedCheckpoint(ModelCheckpoint):
    def _save_topk_checkpoint(self, trainer, monitor_candidates):
        if self.monitor == "val/reward" and not trainer.lightning_module.summary_quality_ok:
            return
        return super()._save_topk_checkpoint(trainer, monitor_candidates)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--summary-model", default=DEFAULT_SUMMARY_MODEL)
    parser.add_argument("--summary-max-new-tokens", type=int, default=32)
    parser.add_argument("--summary-lr", type=float, default=1e-6)
    parser.add_argument("--summary-kl-weight", type=float, default=0.02)
    parser.add_argument("--summary-repeat-weight", type=float, default=0.1)
    parser.add_argument("--summary-audit-size", type=int, default=24)
    parser.add_argument("--summary-max-collapse-fraction", type=float, default=0.5)
    parser.add_argument(
        "--no-validation-comparisons", action="store_true",
        help="Skip the three-way validation comparison while keeping joint validation and summary audits.",
    )
    summary_args, remaining = parser.parse_known_args()
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
    if summary_args.summary_max_new_tokens < 1:
        parser.error("--summary-max-new-tokens must be positive")
    if summary_args.summary_lr <= 0 or min(summary_args.summary_kl_weight, summary_args.summary_repeat_weight) < 0:
        parser.error("Summary learning rate must be positive and penalty weights nonnegative")
    if summary_args.summary_audit_size < 2 or not 0 < summary_args.summary_max_collapse_fraction <= 1:
        parser.error("Summary audit needs at least two prompts and a collapse fraction in (0, 1]")
    options = {
        k: v for k, v in vars(summary_args).items()
        if k not in {"summary_model", "summary_max_new_tokens", "no_validation_comparisons"}
    }

    with patch.object(sys, "argv", [sys.argv[0], *remaining]):
        args = selector_training.parse_args()
    if args.selector_mode != "keywords":
        parser.error("Joint RL requires keyword mode")
    def build_joint_policy(*policy_args, **kwargs):
        return GenerationAugmentedPolicy(
            *policy_args,
            summary_model=summary_args.summary_model,
            summary_max_new_tokens=summary_args.summary_max_new_tokens,
            resume=args.resume_checkpoint is not None,
            reference_kl_weight=summary_args.summary_kl_weight,
            **kwargs,
        )

    # Scope substitutions to this entry point so selector-only callers use their
    # original classes, arguments, data setup, checkpoints and training loop.
    with (
        patch.object(selector_training, "parse_args", return_value=args),
        patch.object(selector_training, "KeySegmentRL4COPolicy", build_joint_policy),
        patch.object(selector_training, "KeySegmentREINFORCE",
                     lambda **kwargs: JointREINFORCE(
                         joint_options=options, run_patience=args.patience,
                         validation_comparisons=not summary_args.no_validation_comparisons,
                         **kwargs
                     )),
        patch.object(selector_training, "ModelCheckpoint", QualityGatedCheckpoint),
    ):
        selector_training.main()


if __name__ == "__main__":
    from train_generation_augmented_selector_rl import main as joint_main

    joint_main()
