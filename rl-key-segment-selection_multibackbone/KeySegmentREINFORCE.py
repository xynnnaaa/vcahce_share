from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tensordict.tensordict import TensorDict

from rl4co.models.rl import REINFORCE

from model import SigmoidCalibrator


class KeySegmentREINFORCE(REINFORCE):
    """RL4CO REINFORCE with BCE calibration reward and optional selection penalties."""

    def __init__(self, *args, **kwargs):
        val_env = kwargs.pop("val_env", None)
        test_env = kwargs.pop("test_env", None)
        reward_mode = str(kwargs.pop("reward_mode", "cal_only")).lower().strip()
        alpha_cal_reward = float(kwargs.pop("alpha_cal_reward", 0.1))
        beta_cal_loss = float(kwargs.pop("beta_cal_loss", 1.0))
        selection_length_penalty = float(kwargs.pop("selection_length_penalty", 0.0))
        generic_word_penalty = float(kwargs.pop("generic_word_penalty", 0.0))
        selection_count_target = int(kwargs.pop("selection_count_target", 0))
        selection_count_target_ratio = float(kwargs.pop("selection_count_target_ratio", 0.0))
        early_stop_penalty = float(kwargs.pop("early_stop_penalty", 0.0))
        contrastive_reward_weight = float(kwargs.pop("contrastive_reward_weight", 0.0))
        contrastive_negative_margin = float(kwargs.pop("contrastive_negative_margin", 0.5))
        entropy_weight = float(kwargs.pop("entropy_weight", 0.0))
        selection_example_limit = int(kwargs.pop("selection_example_limit", 0))
        selection_example_every_n_epochs = int(kwargs.pop("selection_example_every_n_epochs", 1))
        selection_example_log_path = kwargs.pop("selection_example_log_path", None)
        epoch_metrics_log_path = kwargs.pop("epoch_metrics_log_path", None)
        train_error_audit_log_path = kwargs.pop("train_error_audit_log_path", None)
        selector_config = dict(kwargs.pop("selector_config", {}) or {})
        super().__init__(*args, **kwargs)
        # Do not register validation/test environments as Lightning submodules.
        # They are dataset/evaluation helpers, not trainable model components.
        object.__setattr__(self, "val_env", val_env)
        object.__setattr__(self, "test_env", test_env)
        self.reward_mode = reward_mode
        self.alpha_cal_reward = alpha_cal_reward
        self.beta_cal_loss = beta_cal_loss
        self.selection_length_penalty = selection_length_penalty
        self.generic_word_penalty = generic_word_penalty
        self.selection_count_target = selection_count_target
        self.selection_count_target_ratio = selection_count_target_ratio
        self.early_stop_penalty = early_stop_penalty
        self.contrastive_reward_weight = contrastive_reward_weight
        self.contrastive_negative_margin = contrastive_negative_margin
        self.entropy_weight = entropy_weight
        self.selection_example_limit = max(0, selection_example_limit)
        self.selection_example_every_n_epochs = max(1, selection_example_every_n_epochs)
        self.selection_example_log_path = (
            Path(selection_example_log_path) if selection_example_log_path else None
        )
        self._selection_example_counts: dict[tuple[str, int], int] = {}
        self.epoch_metrics_log_path = (
            Path(epoch_metrics_log_path) if epoch_metrics_log_path else None
        )
        self.train_error_audit_log_path = (
            Path(train_error_audit_log_path) if train_error_audit_log_path else None
        )
        self.selector_config = selector_config
        self._epoch_classification: dict[str, list[dict[str, Any]]] = {
            "train": [], "val": []
        }
        self._epoch_optimization: dict[str, list[dict[str, float]]] = {
            "train": [], "val": []
        }
        self.calibrator = SigmoidCalibrator(threshold=0.5, gamma=10.0)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["selector_config"] = dict(self.selector_config)
        if (
            self.selector_config.get("architecture") == "hf_transformer"
            and not self.selector_config.get("train_backbone", False)
        ):
            state = checkpoint.get("state_dict", {})
            prefix = "policy.selector.contextualizer."
            for key in [
                name
                for name in state
                if name.startswith(prefix)
                and ".lora_A." not in name
                and ".lora_B." not in name
            ]:
                del state[key]

    def _rows_for_td(self, td: TensorDict, env) -> list[Any]:
        active = getattr(env.generator, "active_dynamic_rows", None)
        source = active if active is not None else env.generator.rows
        return [source[int(index)] for index in td["row_indices"].detach().cpu().tolist()]

    def setup(self, stage: str | None = None):
        super().setup(stage)
        device = getattr(self, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        for env in [self.env, self.val_env, self.test_env]:
            if env is None:
                continue
            env.to(device)
            if hasattr(env, "encoder"):
                env.encoder.to(device)
            if hasattr(env, "generator"):
                env.generator.device = torch.device(device)
            if hasattr(env, "compute_device"):
                env.compute_device = torch.device(device)

    def _phase_env(self, phase: str):
        if phase == "val" and self.val_env is not None:
            return self.val_env
        if phase == "test" and self.test_env is not None:
            return self.test_env
        return self.env

    def _maybe_log_selection_examples(
        self, td: TensorDict, policy_out: dict[str, Any], env, phase: str
    ) -> None:
        """Print and persist a few selected-key examples per phase and epoch."""
        if self.selection_example_limit <= 0 or phase not in {"train", "val"}:
            return
        trainer = getattr(self, "trainer", None)
        if trainer is not None and getattr(trainer, "sanity_checking", False):
            return
        if trainer is not None and not getattr(trainer, "is_global_zero", True):
            return
        epoch = int(getattr(self, "current_epoch", 0))
        if epoch % self.selection_example_every_n_epochs != 0:
            return
        key = (phase, epoch)
        already = self._selection_example_counts.get(key, 0)
        remaining = self.selection_example_limit - already
        if remaining <= 0:
            return

        row_indices = td["row_indices"].detach().cpu().tolist()
        similarities = policy_out["reward"].detach().reshape(-1).cpu().tolist()
        actions = policy_out["actions"].detach()
        count = min(remaining, len(row_indices))
        records = []
        with torch.no_grad():
            logits = self.calibrator(policy_out["reward"].detach().reshape(-1))
            probabilities = torch.sigmoid(logits).cpu().tolist()
        for batch_index in range(count):
            row_index = int(row_indices[batch_index])
            rows = self._rows_for_td(td, env)
            row = rows[batch_index]
            selected_a = env.selected_text(row, actions[batch_index], "a")
            selected_b = env.selected_text(row, actions[batch_index], "b")
            metadata = dict(row.metadata or {})
            record = {
                "epoch": epoch + 1,
                "phase": phase,
                "decode": "sample" if phase == "train" else "greedy",
                "row_index": row_index,
                "correct": int(row.correct),
                "id_a": metadata.get("id_a"),
                "id_b": metadata.get("id_b"),
                "prompt_a": metadata.get("prompt_a", " ".join(row.segments_a)),
                "prompt_b": metadata.get("prompt_b", " ".join(row.segments_b)),
                "segments_a": row.segments_a,
                "segments_b": row.segments_b,
                "selected_a": selected_a.splitlines(),
                "selected_b": selected_b.splitlines(),
                "selected_text_a": selected_a,
                "selected_text_b": selected_b,
                "similarity": float(similarities[batch_index]),
                "match_probability": float(probabilities[batch_index]),
                "negative_sampling": metadata.get("negative_sampling"),
                "negative_id_scope": metadata.get("negative_id_scope"),
                "mining_similarity": metadata.get("mining_similarity"),
            }
            records.append(record)
            message = "[key-selection-example] " + json.dumps(record, ensure_ascii=False)
            try:
                self.print(message)
            except Exception:
                print(message, flush=True)

        if records and self.selection_example_log_path is not None:
            self.selection_example_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.selection_example_log_path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._selection_example_counts[key] = already + len(records)

    def _log_selection_metrics(
        self, td: TensorDict, policy_out: dict[str, Any], env, phase: str
    ) -> None:
        """Log policy entropy and selected/unique keyword counts."""
        actions = policy_out["actions"]
        steps = int(env.action_steps)
        count_a = (actions[:, :steps] >= 0).float().sum(dim=1)
        count_b = (actions[:, steps:2 * steps] >= 0).float().sum(dim=1)
        average_count = (count_a + count_b) * 0.5
        question_coverage_values = []
        for side_index, side in enumerate(("a", "b")):
            side_actions = actions[:, side_index * steps:(side_index + 1) * steps]
            question_mask = td[f"question_segment_mask_{side}"].to(actions.device)
            eligible = question_mask.any(dim=1)
            chosen_indices = side_actions.clamp_min(0)
            chosen_question = question_mask.gather(1, chosen_indices)
            chosen_question = chosen_question & (side_actions >= 0)
            covered = chosen_question.any(dim=1)
            # Rows without any usable current-question word are excluded from
            # the guarantee metric rather than counted as failures.
            if eligible.any():
                question_coverage_values.append(covered[eligible].float())

        rows = self._rows_for_td(td, env)
        unique_a = []
        unique_b = []
        for batch_index, row in enumerate(rows):
            for side, destination in (("a", unique_a), ("b", unique_b)):
                segments = row.segments_a if side == "a" else row.segments_b
                indexes = env._selected_indices(actions[batch_index], side)
                unique = {
                    segments[index].strip().casefold()
                    for index in indexes
                    if index < len(segments) and segments[index].strip()
                }
                destination.append(float(len(unique)))
        unique_a_tensor = torch.tensor(unique_a, dtype=torch.float32, device=actions.device)
        unique_b_tensor = torch.tensor(unique_b, dtype=torch.float32, device=actions.device)
        unique_average = (unique_a_tensor + unique_b_tensor) * 0.5
        entropy = policy_out["entropy"].detach().mean()
        batch_size = int(actions.shape[0])
        is_train = phase == "train"
        try:
            self.log(f"{phase}/entropy", entropy, on_step=is_train, on_epoch=True,
                     prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/selected_count_a", count_a.mean(), on_step=is_train, on_epoch=True,
                     prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/selected_count_b", count_b.mean(), on_step=is_train, on_epoch=True,
                     prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/selected_count", average_count.mean(), on_step=is_train, on_epoch=True,
                     prog_bar=True, batch_size=batch_size)
            self.log(f"{phase}/unique_selected_count_a", unique_a_tensor.mean(), on_step=is_train,
                     on_epoch=True, prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/unique_selected_count_b", unique_b_tensor.mean(), on_step=is_train,
                     on_epoch=True, prog_bar=False, batch_size=batch_size)
            self.log(f"{phase}/unique_selected_count", unique_average.mean(), on_step=is_train,
                     on_epoch=True, prog_bar=False, batch_size=batch_size)
            if question_coverage_values:
                question_coverage = torch.cat(question_coverage_values).mean()
                self.log(
                    f"{phase}/question_keyword_coverage",
                    question_coverage,
                    on_step=is_train,
                    on_epoch=True,
                    prog_bar=False,
                    batch_size=batch_size,
                )
        except Exception:
            pass

    def _collect_epoch_classification(
        self, td: TensorDict, policy_out: dict[str, Any], env, phase: str
    ) -> None:
        if phase not in self._epoch_classification:
            return
        similarities = policy_out["reward"].detach().reshape(-1).cpu().tolist()
        labels = td["correct"].detach().reshape(-1).cpu().tolist()
        actions = policy_out["actions"].detach()
        rows = self._rows_for_td(td, env)
        for index, row in enumerate(rows):
            metadata = dict(row.metadata or {})
            self._epoch_classification[phase].append(
                {
                    "similarity": float(similarities[index]),
                    "label": int(float(labels[index]) >= 0.5),
                    "id_a": metadata.get("id_a"),
                    "id_b": metadata.get("id_b"),
                    "pair_index_a": metadata.get("pair_index_a"),
                    "pair_index_b": metadata.get("pair_index_b"),
                    "prompt_a": metadata.get("prompt_a", " ".join(row.segments_a)),
                    "prompt_b": metadata.get("prompt_b", " ".join(row.segments_b)),
                    "selected_text_a": env.selected_text(row, actions[index], "a"),
                    "selected_text_b": env.selected_text(row, actions[index], "b"),
                    "dynamic_anchor_key": metadata.get("dynamic_anchor_key"),
                    "dynamic_sample_group": metadata.get("dynamic_sample_group"),
                    "dynamic_sample_role": metadata.get("dynamic_sample_role"),
                    "negative_sampling": metadata.get("negative_sampling"),
                }
            )

    def _collect_epoch_optimization(
        self, output: dict[str, Any], phase: str, batch_size: int
    ) -> None:
        if phase not in self._epoch_optimization:
            return
        record: dict[str, float] = {"weight": float(batch_size)}
        for name in (
            "loss", "bce", "reward_raw", "reward_shaped",
            "contrastive_loss", "early_stop_shortfall",
        ):
            value = output.get(name)
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().float().mean().cpu().item()
            record[name] = float(value)
        self._epoch_optimization[phase].append(record)

    @staticmethod
    def _oracle_threshold_accuracy(
        similarities: list[float], labels: list[int]
    ) -> tuple[float, float]:
        if not similarities:
            return 0.0, 0.5
        candidates = [-1.000001, 1.000001]
        unique = sorted(set(similarities))
        candidates.extend(unique)
        candidates.extend((left + right) * 0.5 for left, right in zip(unique, unique[1:]))
        best_accuracy = -1.0
        best_threshold = 0.5
        for threshold in candidates:
            correct = sum(
                int((similarity >= threshold) == bool(label))
                for similarity, label in zip(similarities, labels)
            )
            accuracy = correct / len(labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
        return best_accuracy, best_threshold

    def _ideal_bounds(self, labels: torch.Tensor) -> tuple[float, float]:
        device = self.calibrator.threshold.device
        labels = labels.to(device=device, dtype=torch.float32)
        ideal_similarity = torch.where(labels >= 0.5, 1.0, -1.0)
        with torch.no_grad():
            ideal_bce = F.binary_cross_entropy_with_logits(
                self.calibrator(ideal_similarity), labels, reduction="none"
            )
            cal_reward = -ideal_bce
            if self.reward_mode == "contrastive_only":
                reward = torch.zeros_like(labels)
            elif self.reward_mode == "signed_similarity":
                reward = torch.ones_like(labels)
            elif self.reward_mode == "signed_similarity_plus_cal":
                reward = torch.ones_like(labels) + self.alpha_cal_reward * cal_reward
            else:
                reward = cal_reward
        return float(reward.mean().cpu()), float(ideal_bce.mean().cpu())

    def _append_epoch_metrics(self, record: dict[str, Any]) -> None:
        if self.epoch_metrics_log_path is None:
            return
        jsonl_path = self.epoch_metrics_log_path
        csv_path = jsonl_path.with_suffix(".csv")
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        write_header = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _finalize_epoch_metrics(self, phase: str) -> None:
        samples = self._epoch_classification.get(phase, [])
        if not samples:
            return
        similarities = [item["similarity"] for item in samples]
        labels = [item["label"] for item in samples]
        threshold = float(self.calibrator.threshold.detach().cpu())
        predictions = [int(value >= threshold) for value in similarities]
        accuracy = sum(p == y for p, y in zip(predictions, labels)) / len(labels)
        positive_indexes = [i for i, label in enumerate(labels) if label == 1]
        negative_indexes = [i for i, label in enumerate(labels) if label == 0]
        positive_accuracy = (
            sum(predictions[i] == 1 for i in positive_indexes) / len(positive_indexes)
            if positive_indexes else 0.0
        )
        negative_accuracy = (
            sum(predictions[i] == 0 for i in negative_indexes) / len(negative_indexes)
            if negative_indexes else 0.0
        )
        oracle_accuracy, oracle_threshold = self._oracle_threshold_accuracy(
            similarities, labels
        )
        reward_upper, bce_lower = self._ideal_bounds(torch.tensor(labels))
        optimization = self._epoch_optimization.get(phase, [])
        total_weight = sum(item["weight"] for item in optimization) or 1.0

        def weighted(name: str) -> float | None:
            values = [item for item in optimization if name in item]
            if not values:
                return None
            weight = sum(item["weight"] for item in values) or total_weight
            return sum(item[name] * item["weight"] for item in values) / weight

        record = {
            "epoch": int(self.current_epoch) + 1,
            "phase": phase,
            "samples": len(samples),
            "positive_samples": len(positive_indexes),
            "negative_samples": len(negative_indexes),
            "accuracy": accuracy,
            "positive_accuracy": positive_accuracy,
            "negative_accuracy": negative_accuracy,
            "accuracy_oracle_threshold_upper_bound": oracle_accuracy,
            "accuracy_gap_to_oracle": oracle_accuracy - accuracy,
            "classification_threshold": threshold,
            "oracle_threshold": oracle_threshold,
            "mean_similarity": sum(similarities) / len(similarities),
            "reward": weighted("reward_shaped"),
            "reward_raw": weighted("reward_raw"),
            "reward_theoretical_upper_bound": reward_upper,
            "loss": weighted("loss"),
            "bce": weighted("bce"),
            "bce_theoretical_lower_bound": bce_lower,
            "contrastive_loss": weighted("contrastive_loss"),
            "early_stop_shortfall": weighted("early_stop_shortfall"),
        }
        self._append_epoch_metrics(record)
        batch_size = len(samples)
        self.log(f"{phase}/accuracy", accuracy, prog_bar=True, batch_size=batch_size)
        self.log(f"{phase}/positive_accuracy", positive_accuracy, batch_size=batch_size)
        self.log(f"{phase}/negative_accuracy", negative_accuracy, batch_size=batch_size)
        self.log(f"{phase}/accuracy_oracle_upper_bound", oracle_accuracy, batch_size=batch_size)
        self.log(f"{phase}_accuracy", accuracy, batch_size=batch_size)

        if phase == "train" and self.train_error_audit_log_path is not None:
            self.train_error_audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.train_error_audit_log_path.open("a", encoding="utf-8") as handle:
                for item, prediction in zip(samples, predictions):
                    if prediction == item["label"]:
                        continue
                    error = {
                        "epoch": int(self.current_epoch) + 1,
                        "classification": "FN" if item["label"] == 1 else "FP",
                        "predicted": prediction,
                        "threshold": threshold,
                        "match_probability": float(torch.sigmoid(
                            self.calibrator(torch.tensor(
                                [item["similarity"]],
                                device=self.calibrator.threshold.device,
                            ))
                        ).detach().cpu()[0]),
                        **item,
                    }
                    handle.write(json.dumps(error, ensure_ascii=False) + "\n")

        try:
            self.print("[epoch-metrics] " + json.dumps(record, ensure_ascii=False))
        except Exception:
            print("[epoch-metrics] " + json.dumps(record, ensure_ascii=False), flush=True)

    def on_train_epoch_start(self) -> None:
        parent = getattr(super(), "on_train_epoch_start", None)
        if parent is not None:
            parent()
        self._epoch_classification["train"] = []
        self._epoch_optimization["train"] = []

    def on_train_epoch_end(self) -> None:
        self._finalize_epoch_metrics("train")
        parent = getattr(super(), "on_train_epoch_end", None)
        if parent is not None:
            parent()

    def on_validation_epoch_start(self) -> None:
        parent = getattr(super(), "on_validation_epoch_start", None)
        if parent is not None:
            parent()
        trainer = getattr(self, "trainer", None)
        if trainer is None or not getattr(trainer, "sanity_checking", False):
            self._epoch_classification["val"] = []
            self._epoch_optimization["val"] = []

    def on_validation_epoch_end(self) -> None:
        trainer = getattr(self, "trainer", None)
        if trainer is None or not getattr(trainer, "sanity_checking", False):
            self._finalize_epoch_metrics("val")
        parent = getattr(super(), "on_validation_epoch_end", None)
        if parent is not None:
            parent()

    def _selection_count_shortfall(
        self, td: TensorDict, actions: torch.Tensor, env
    ) -> torch.Tensor:
        """Return per-sample soft penalty for stopping below the target count.

        The target is applied independently to the two prompts and clipped to
        each prompt's available candidate count, so genuinely short prompts
        are not penalized for being unable to reach the configured target.
        """
        if self.selection_count_target <= 0 and self.selection_count_target_ratio <= 0.0:
            return torch.zeros(actions.shape[0], device=actions.device)
        steps = int(env.action_steps)
        selected_a = (actions[:, :steps] >= 0).float().sum(dim=1)
        selected_b = (actions[:, steps:2 * steps] >= 0).float().sum(dim=1)
        available_a = td["segment_mask_a"].float().sum(dim=1).to(actions.device)
        available_b = td["segment_mask_b"].float().sum(dim=1).to(actions.device)
        if self.selection_count_target_ratio > 0.0:
            # ceil enforces "at least this fraction": 30% of 11 candidates
            # requires 4 selections rather than silently rounding down to 3.
            target_a = torch.ceil(available_a * self.selection_count_target_ratio)
            target_b = torch.ceil(available_b * self.selection_count_target_ratio)
        else:
            target_a = torch.full_like(available_a, float(self.selection_count_target))
            target_b = torch.full_like(available_b, float(self.selection_count_target))
        # A target above max_k is unreachable. Cap it at the actual number of
        # actions available to the policy while retaining the requested ratio
        # whenever max_k permits it.
        reachable_a = torch.minimum(available_a, torch.full_like(available_a, float(steps)))
        reachable_b = torch.minimum(available_b, torch.full_like(available_b, float(steps)))
        target_a = torch.minimum(target_a, reachable_a).clamp_min(1.0)
        target_b = torch.minimum(target_b, reachable_b).clamp_min(1.0)
        shortfall_a = (target_a - selected_a).clamp_min(0.0) / target_a
        shortfall_b = (target_b - selected_b).clamp_min(0.0) / target_b
        return 0.5 * (shortfall_a + shortfall_b)

    def _shape_reward(
        self, td: TensorDict, policy_out: dict[str, Any], env=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        used_env = env if env is not None else self.env
        sim = policy_out["reward"].reshape(-1)
        labels = td["correct"].float().reshape(-1).to(sim.device)
        logits = self.calibrator(sim.detach())
        bce_per = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        cal_reward = -bce_per.detach()
        sign = 2.0 * (labels >= 0.5).float() - 1.0
        signed_sim = sim * sign
        if self.reward_mode == "contrastive_only":
            shaped = torch.zeros_like(sim)
        elif self.reward_mode == "signed_similarity":
            shaped = signed_sim
        elif self.reward_mode == "signed_similarity_plus_cal":
            shaped = signed_sim + self.alpha_cal_reward * cal_reward
        else:
            shaped = cal_reward
        # Pairwise margin contrastive objective. Since keyword actions are
        # discrete and the BGE encoder is frozen, its negative value is used as
        # a REINFORCE reward rather than directly back-propagated as a tensor
        # loss. Positives are pushed toward cosine 1; negatives are penalized
        # only while their cosine exceeds the configured margin.
        contrastive_per = (
            labels * (1.0 - sim)  
            + (1.0 - labels) * F.relu(sim - self.contrastive_negative_margin)
        )
        if self.contrastive_reward_weight > 0.0:
            shaped = shaped - self.contrastive_reward_weight * contrastive_per.detach()
        if self.selection_length_penalty > 0.0 or self.generic_word_penalty > 0.0:
            length_penalty, generic_penalty = used_env.selection_regularizer(td, policy_out["actions"])
            shaped = shaped - self.selection_length_penalty * length_penalty.to(shaped.device)
            shaped = shaped - self.generic_word_penalty * generic_penalty.to(shaped.device)
        shortfall = self._selection_count_shortfall(td, policy_out["actions"], used_env)
        target_enabled = (
            self.selection_count_target > 0 or self.selection_count_target_ratio > 0.0
        )
        if self.early_stop_penalty > 0.0 and target_enabled:
            shaped = shaped - self.early_stop_penalty * shortfall.to(shaped.device)
        return (
            shaped.reshape_as(policy_out["reward"]),
            bce_per.mean(),
            shortfall,
            contrastive_per.mean(),
        )

    def shared_step(self, batch, batch_idx: int, phase: str, dataloader_idx: int | None = None):#rl4co每个step调用这个
        env = self._phase_env(phase)
        td = env.reset(batch)
        out = self.policy(td, env, phase=phase, select_best=phase != "train")
        self._collect_epoch_classification(td, out, env, phase)
        self._maybe_log_selection_examples(td, out, env, phase)
        self._log_selection_metrics(td, out, env, phase)
        if phase == "train":
            out = self.calculate_loss(td, batch, out)
        else:
            raw_reward = out["reward"].detach().mean()
            shaped, bce, shortfall, contrastive_loss = self._shape_reward(td, out, env=env)
            out["reward"] = shaped
            out["bce"] = bce.detach()
            out["reward_raw"] = raw_reward
            out["reward_shaped"] = shaped.detach().mean()
            out["early_stop_shortfall"] = shortfall.detach().mean()
            out["contrastive_loss"] = contrastive_loss.detach()
        self._collect_epoch_optimization(out, phase, int(td.batch_size[0]))
        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}

    def calculate_loss(self, td, batch, policy_out: dict, reward=None, log_likelihood=None):
        shaped_reward, bce_loss, shortfall, contrastive_loss = self._shape_reward(
            td, policy_out, env=self.env
        )
        entropy_mean = policy_out["entropy"].mean()
        out = super().calculate_loss(
            td,
            batch,
            policy_out,
            reward=shaped_reward,
            log_likelihood=policy_out.get("log_likelihood", log_likelihood),
        )
        if isinstance(out, dict):
            out["loss"] = (
                out.get("loss", torch.tensor(0.0, device=bce_loss.device))
                + self.beta_cal_loss * bce_loss
                - self.entropy_weight * entropy_mean
            )
            out["bce"] = bce_loss.detach()
            out["entropy_regularization"] = entropy_mean.detach()
            out["reward_raw"] = policy_out["reward"].detach().mean()
            out["reward_shaped"] = shaped_reward.detach().mean()
            out["early_stop_shortfall"] = shortfall.detach().mean()
            out["contrastive_loss"] = contrastive_loss.detach()
        try:
            self.log("train/bce", bce_loss.detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/reward_raw", policy_out["reward"].detach().mean(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/reward_shaped", shaped_reward.detach().mean(), on_step=True, on_epoch=True, prog_bar=True)
            self.log("train/entropy_regularization", entropy_mean.detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/entropy_bonus", (self.entropy_weight * entropy_mean).detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log("train/early_stop_shortfall", shortfall.detach().mean(), on_step=True, on_epoch=True, prog_bar=False)
            self.log(
                "train/early_stop_penalty",
                (self.early_stop_penalty * shortfall.detach().mean()),
                on_step=True, on_epoch=True, prog_bar=False,
            )
            self.log("train/contrastive_loss", contrastive_loss.detach(), on_step=True, on_epoch=True, prog_bar=False)
            self.log(
                "train/contrastive_reward_penalty",
                (self.contrastive_reward_weight * contrastive_loss.detach()),
                on_step=True, on_epoch=True, prog_bar=False,
            )
            self.log("calibrator/threshold", self.calibrator.threshold.detach(), on_step=False, on_epoch=True)
            self.log("calibrator/gamma", self.calibrator.log_gamma.exp().detach(), on_step=False, on_epoch=True)
        except Exception:
            pass
        return out
