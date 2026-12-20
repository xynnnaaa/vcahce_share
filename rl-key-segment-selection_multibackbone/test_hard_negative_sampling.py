import argparse
import json
from unittest.mock import Mock

import pytest
import torch

from data import DynamicPromptPairSampler, PromptSample
from hard_negative_sampling import add_arguments, load_pools, nearest_pools, validate_arguments


def sampler():
    rows = [PromptSample(str(i), [str(i)], label, str(i), str(i), "", [], [], task)
            for i, (label, task) in enumerate([
                ("one", "a"), ("one", "a"), ("two", "a"), ("three", "a"), ("four", "b")
            ])]
    return DynamicPromptPairSampler([], prompt_catalog=rows)


def test_eligible_neighbors_and_sampling():
    s = sampler()
    # The anchor itself, its positive, and the closest cross-task hit are invalid.
    vectors = torch.tensor([[1,0], [1,0], [8,2], [0,1], [1,0]])
    pools = nearest_pools(s, vectors, 1, block=1)
    assert pools == {"0": ["2"], "1": ["2"]}
    s.hard_pools, s.hard_ratio = pools, 1.0
    pos, neg = s.sample([0])
    assert pos.correct == 1 and pos.metadata["pair_index_b"] == "1"
    assert neg.correct == 0 and neg.metadata["pair_index_b"] == "2"
    assert neg.metadata["negative_sampling"] == "hard"
    s.hard_pools["0"] = []
    assert s.sample([0])[1].metadata["negative_sampling"] == "fallback"


def test_disabled_preserves_rng():
    a,b = sampler(), sampler()
    a.hard_pools = {"0": ["2"]}
    a.hard_ratio = 0
    aa, bb = a.sample([0]*32), b.sample([0]*32)
    for x,y in zip(aa,bb):
        x.metadata.pop("negative_sampling", None)
        assert x == y


def test_fixed_pool_filtering():
    path = Mock()
    path.read_text.return_value = json.dumps({"0":["99","2","3"],"1":["3"]})
    assert load_pools(path, sampler(), 1) == {"0":["2"],"1":["3"]}
    path.read_text.return_value = json.dumps({"0":["1"],"1":["3"]})
    with pytest.raises(ValueError, match="Invalid hard negative"):
        load_pools(path, sampler(), 1)


@pytest.mark.parametrize("args", [
    ["--hard-negative-ratio","1.2"], ["--hard-negative-top-k","0"],
    ["--hard-negative-refresh-epochs","0"],
    ["--hard-negative-mode","selected_keywords","--hard-negative-pools","x"],
])
def test_invalid_options(args):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    parser.set_defaults(dynamic_prompt_pair_sampling=True, similarity_mode="concatenated_cosine")
    with pytest.raises(ValueError):
        validate_arguments(parser.parse_args(["--hard-negative-sampling", *args]))
