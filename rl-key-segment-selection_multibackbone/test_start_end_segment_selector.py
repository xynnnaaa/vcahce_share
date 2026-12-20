import torch

from model import StartEndSegmentPointerPolicy
from segment_prompts import segment_prompt


def test_english_word_segmentation_preserves_contractions_and_hyphens():
    assert segment_prompt(
        "How do I re-open John's invoice?",
        keep_section=False,
        word_tokenizer="english",
    ) == ["How", "do", "I", "re-open", "John's", "invoice"]


def test_start_end_selector_returns_contiguous_word_union_and_gradients():
    torch.manual_seed(3)
    policy = StartEndSegmentPointerPolicy(
        embedding_dim=8,
        hidden_dim=16,
        layers=1,
        heads=4,
        min_span_length=2,
    )
    embeddings = torch.randn(2, 6, 8)
    valid = torch.tensor(
        [[True, True, True, True, True, True],
         [True, True, True, True, False, False]]
    )
    selection = policy.select(
        embeddings, valid, max_k=2, min_k=1, greedy=False
    )
    assert selection.span_starts is not None
    assert selection.span_ends is not None
    assert selection.span_mask is not None
    assert selection.indices.shape == valid.shape
    assert selection.selected_mask.shape == valid.shape
    assert not bool((selection.selected_mask & ~valid).any())
    for row in range(2):
        for start, end, keep in zip(
            selection.span_starts[row],
            selection.span_ends[row],
            selection.span_mask[row],
        ):
            if bool(keep):
                assert int(end - start) >= 2
                assert bool(selection.selected_mask[row, int(start):int(end)].all())
    loss = -selection.log_likelihood.mean()
    loss.backward()
    assert policy.key.weight.grad is not None
    assert policy.end_key.weight.grad is not None


def test_start_end_selector_reserves_room_for_minimum_span_count():
    torch.manual_seed(7)
    policy = StartEndSegmentPointerPolicy(
        embedding_dim=8,
        hidden_dim=16,
        layers=1,
        heads=4,
        min_span_length=2,
    )
    embeddings = torch.randn(1, 6, 8)
    valid = torch.ones(1, 6, dtype=torch.bool)
    selection = policy.select(
        embeddings, valid, max_k=2, min_k=2, greedy=False
    )
    assert int(selection.span_mask.sum()) == 2
