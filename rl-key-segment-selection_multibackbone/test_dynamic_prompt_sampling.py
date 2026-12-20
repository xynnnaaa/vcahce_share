from data import DynamicPromptPairSampler, SegmentPair


def _pair(a, b, label, index_a, index_b, id_a=1, id_b=1):
    return SegmentPair(
        segments_a=[a],
        segments_b=[b],
        correct=float(label),
        metadata={
            "pair_index_a": str(index_a),
            "pair_index_b": str(index_b),
            "prompt_a": a,
            "prompt_b": b,
            "id_a": str(id_a),
            "id_b": str(id_b),
        },
    )


def test_dynamic_sampler_emits_grouped_positive_and_negative_pairs():
    sampler = DynamicPromptPairSampler(
        [
            _pair("anchor", "positive-1", 1, 1, 2),
            _pair("anchor", "positive-2", 1, 1, 3),
            _pair("anchor", "negative-1", 0, 1, 4, 1, 2),
            _pair("negative-2", "anchor", 0, 5, 1, 3, 1),
        ],
        seed=42,
    )

    sampled = sampler.sample([0, 0, 0])

    assert len(sampled) == 6
    for positive, negative in zip(sampled[::2], sampled[1::2]):
        assert positive.correct == 1.0
        assert negative.correct == 0.0
        assert positive.metadata["dynamic_anchor_key"] == "pair_index:1"
        assert negative.metadata["dynamic_anchor_key"] == "pair_index:1"
        assert (
            positive.metadata["dynamic_sample_group"]
            == negative.metadata["dynamic_sample_group"]
        )
        assert positive.metadata["prompt_a"] == "anchor"
        assert negative.metadata["prompt_a"] == "anchor"
