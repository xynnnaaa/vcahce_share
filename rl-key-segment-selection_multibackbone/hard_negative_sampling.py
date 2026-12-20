"""Training-only hard-negative mining for dynamic prompt-pair sampling."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback

from data import _make_pair


def add_arguments(parser):
    group = parser.add_argument_group("Dynamic hard negatives (training only)")
    group.add_argument("--hard-negative-sampling", action="store_true",
                       help="Mix nearest different-ID_Set prompts into dynamic negatives.")
    group.add_argument("--hard-negative-ratio", type=float, default=0.5,
                       help="Probability of using the hard pool for each negative draw.")
    group.add_argument("--hard-negative-top-k", type=int, default=32)
    group.add_argument("--hard-negative-mode", choices=("full_prompt", "selected_keywords"),
                       default="full_prompt", help="Mine once on original prompts or periodically on greedy selections.")
    group.add_argument("--hard-negative-refresh-epochs", type=int, default=5)
    group.add_argument("--hard-negative-pools", type=Path,
                       help="Optional precomputed full_prompt JSON: pair_index -> ranked negative pair_indices.")


def validate_arguments(args):
    if not args.hard_negative_sampling:
        return
    if not args.dynamic_prompt_pair_sampling:
        raise ValueError("Hard negatives require --dynamic-prompt-pair-sampling")
    if not 0 <= args.hard_negative_ratio <= 1:
        raise ValueError("--hard-negative-ratio must be between 0 and 1")
    if args.hard_negative_top_k < 1 or args.hard_negative_refresh_epochs < 1:
        raise ValueError("Hard-negative top-k and refresh interval must be positive")
    if args.hard_negative_mode == "selected_keywords":
        if args.hard_negative_pools:
            raise ValueError("Fixed pools cannot refresh from selected keywords")
        if args.similarity_mode != "concatenated_cosine":
            raise ValueError("selected_keywords mining requires concatenated_cosine")


def eligible(a, b):
    return a.id_set != b.id_set and a.dataset_name == b.dataset_name


def load_pools(path, sampler, k):
    raw = json.loads(path.read_text(encoding="utf-8"))
    prompts = sampler.prompts
    lookup = {p.pair_index: key for key, p in prompts.items()}
    if "" in lookup or len(lookup) != len(prompts):
        raise ValueError("Fixed pools require unique nonempty pair_index values")
    result = {}
    for key in sampler.anchor_keys:
        a = prompts[key]
        ids = raw.get(a.pair_index)
        if not isinstance(ids, list):
            raise ValueError(f"Missing hard-negative list for {a.pair_index}")
        pool = []
        for idx in ids:
            other = lookup.get(str(idx))
            if other is None:  # excluded by max-segments-per-prompt
                continue
            if not eligible(a, prompts[other]):
                raise ValueError(f"Invalid hard negative {a.pair_index} -> {idx}")
            if other not in pool:
                pool.append(other)
            if len(pool) == k:
                break
        result[key] = pool
    return result


def nearest_pools(sampler, vectors, k, block=256):
    """Rank in bounded chunks. Only train prompts from the same task compete."""
    keys = list(sampler.prompts)
    labels, tasks = {}, {}
    samples = list(sampler.prompts.values())
    ids = torch.tensor([labels.setdefault(p.id_set, len(labels)) for p in samples], device=vectors.device)
    datasets = torch.tensor([tasks.setdefault(p.dataset_name, len(tasks)) for p in samples], device=vectors.device)
    if not torch.isfinite(vectors).all():
        raise ValueError("Non-finite hard-negative embedding")
    vectors = torch.nn.functional.normalize(vectors.float(), dim=1)
    pools = {}
    for start in range(0, len(keys), block):
        part = slice(start, start + block)
        scores = vectors[part] @ vectors.T
        mask = (ids[part, None] != ids) & (datasets[part, None] == datasets)
        scores.masked_fill_(~mask, -torch.inf)
        values, indices = scores.topk(min(k, len(keys)))
        for key, row, scores_row in zip(keys[part], indices.tolist(), values.tolist()):
            if key in sampler.positive_keys:
                pools[key] = [keys[j] for j, v in zip(row, scores_row) if v != -torch.inf]
    return pools


def selected_texts(env, policy, samples):
    """Use the training policy's own masks, separators and action decoding."""
    gen = env.generator
    old_rows, training = gen.active_dynamic_rows, policy.training
    texts = []
    try:
        policy.eval()
        for start in range(0, len(samples), 16):
            batch = samples[start:start+16]
            rows = [_make_pair(a, b, 0., group_id="mine", role="negative")
                    for a, b in zip(batch[::2], batch[1::2] + [batch[-1]])]
            gen.active_dynamic_rows = rows
            td = gen.from_rows(rows, list(range(len(rows))))
            actions = policy(td, env, phase="test", select_best=True)["actions"]
            for row, action in zip(rows, actions):
                texts.extend(env.selected_text(row, action, side) for side in ("a", "b"))
            if len(batch) % 2:
                texts.pop()
    finally:
        gen.active_dynamic_rows = old_rows
        policy.train(training)
    return texts


class HardNegativeMining(Callback):
    def __init__(self, args):
        self.mode = args.hard_negative_mode
        self.ratio = args.hard_negative_ratio
        self.k = args.hard_negative_top_k
        self.refresh = args.hard_negative_refresh_epochs
        self.path = args.hard_negative_pools
        self.metrics_path = Path(args.output_dir) / "hard_negative_metrics.jsonl"
        self.ready = False

    @torch.no_grad()
    def on_train_epoch_start(self, trainer, pl_module):
        env = pl_module.env
        sampler = env.generator.dynamic_prompt_sampler
        sampler.negative_counts.clear()
        if self.ready and (self.mode == "full_prompt" or trainer.current_epoch % self.refresh):
            return
        if self.path:
            pools = load_pools(self.path, sampler, self.k)
        else:
            samples = list(sampler.prompts.values())
            if self.mode == "selected_keywords":
                texts = selected_texts(env, pl_module.policy, samples)
            else:
                texts = [p.prompt.strip() for p in samples]
                if not all(texts):
                    raise ValueError("full_prompt mining requires nonempty prompt text")
            vectors = torch.cat([env.encoder.encode_flat(texts[i:i+128], pl_module.device)
                                 for i in range(0, len(texts), 128)])
            pools = nearest_pools(sampler, vectors, self.k)
        covered = sum(bool(pool) for pool in pools.values())
        if not covered:
            raise ValueError("No eligible hard negatives in training data")
        sampler.hard_pools, sampler.hard_ratio = pools, self.ratio
        self.ready = True
        print(f"[hard-negatives] epoch={trainer.current_epoch+1} mode={self.mode} "
              f"top_k={self.k} ratio={self.ratio} covered={covered}/{len(sampler)}", flush=True)

    def on_train_epoch_end(self, trainer, pl_module):
        sampler = pl_module.env.generator.dynamic_prompt_sampler
        metrics = dict(epoch=trainer.current_epoch + 1, mode=self.mode, ratio=self.ratio,
                       top_k=self.k, **{k: sampler.negative_counts.get(k, 0)
                                       for k in ("hard", "random", "fallback")})
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            print(json.dumps(metrics), file=stream)
        print("[hard-negatives]", metrics, flush=True)
