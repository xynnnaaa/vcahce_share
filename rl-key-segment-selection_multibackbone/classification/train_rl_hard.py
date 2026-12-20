import json
import random
from collections import defaultdict
from pathlib import Path

import KeySegmentGenerator as generator
import train_key_segment_selector_rl4co as training
from data import DynamicPromptPairSampler, _make_pair

pools = json.loads(Path(__file__).with_name("train_hard_negative_pools.json").read_text())


class HardNegativeSampler(DynamicPromptPairSampler):
    """Keep positives class-local and mix hard and unrestricted negatives."""

    def __init__(self, rows, seed=42, prompt_catalog=None):
        if not prompt_catalog:
            raise ValueError("Hard-negative training requires a prompt catalog")
        self._rng = random.Random(seed)
        self.prompts = {r.key: r for r in prompt_catalog}
        self.all_keys = list(self.prompts)
        keys_by_index = {r.pair_index: r.key for r in prompt_catalog}
        by_id = defaultdict(list)
        for r in prompt_catalog:
            by_id[r.id_set].append(r.key)
        self.by_id = by_id
        self.hard = {
            key: [keys_by_index[i] for i in pools[self.prompts[key].pair_index] if i in keys_by_index]
            for key in self.all_keys
        }
        self.anchor_keys = sorted(
            key for key in self.all_keys
            if self.hard[key] and any(
                self.prompts[p].prompt != self.prompts[key].prompt
                for p in by_id[self.prompts[key].id_set]
            )
        )
        if not self.anchor_keys:
            raise ValueError("No anchors have both a distinct positive and a hard negative")
        print(f"Hard negatives enabled: {len(self.anchor_keys)} anchors, probability 0.5, up to 32 per anchor")

    def sample(self, anchor_indices):
        pairs = []
        for index in anchor_indices:
            key = self.anchor_keys[int(index) % len(self.anchor_keys)]
            a = self.prompts[key]
            positive = self._rng.choice(self.by_id[a.id_set])
            while self.prompts[positive].prompt == a.prompt:
                positive = self._rng.choice(self.by_id[a.id_set])
            hard = self._rng.random() < 0.5
            negative = self._rng.choice(self.hard[key] if hard else self.all_keys)
            while self.prompts[negative].id_set == a.id_set:
                negative = self._rng.choice(self.all_keys)
            group = f"{key}:{self._rng.getrandbits(64):016x}"
            pairs.append(_make_pair(a, self.prompts[positive], 1., group_id=group, role="positive"))
            pair = _make_pair(a, self.prompts[negative], 0., group_id=group, role="negative")
            pair.metadata["negative_sampling"] = "hard" if hard else "random"
            pairs.append(pair)
        return pairs


generator.DynamicPromptPairSampler = HardNegativeSampler
training.main()
