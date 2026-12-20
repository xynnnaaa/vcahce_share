"""Symmetric mean-of-max cosine on unit keyword vectors, without score rescaling."""
import numpy as np


def _reduce(scores, left, right):
    # The final two dimensions are keyword positions. Never let zero padding
    # beat a negative cosine. Each direction has its own denominator.
    valid = (left[..., :, None] >= 0) & (right[..., None, :] >= 0)
    scores = np.where(valid, scores, -np.inf)
    rows = np.where(left >= 0, scores.max(-1), 0)
    cols = np.where(right >= 0, scores.max(-2), 0)
    return .5 * (rows.sum(-1) / (left >= 0).sum(-1)
                 + cols.sum(-1) / (right >= 0).sum(-1))


class KeywordTable:
    """Store each BGE vector once. A selection is a padded array of vector IDs."""

    def __init__(self, candidates, encode, cap, references=()):
        words = dict.fromkeys(w for row in candidates for w in row)
        words.update(dict.fromkeys(references))
        self.index = {w: i for i, w in enumerate(words)}
        self.vectors = encode(list(words))
        self.ids = [np.array([self.index[w] for w in row]) for row in candidates]
        self.cap = cap

    def pack(self, i, choices):
        out = np.full((len(choices), self.cap), -1, dtype=np.int64)
        for k, choice in enumerate(choices):
            if choice:
                out[k, :len(choice)] = self.ids[i][list(choice)]
            else:
                out[k, 0] = self.index['']  # MR's empty-string initialization
        return out

    def cross(self, left, right):
        """All proposal/neighbor combinations, reusing shared keyword dot products."""
        a, ia = np.unique(left, return_inverse=True)
        b, ib = np.unique(right, return_inverse=True)
        dots = self.vectors[a] @ self.vectors[b].T
        values = dots[ia.reshape(left.shape)[:, None, :, None],
                      ib.reshape(right.shape)[None, :, None, :]]
        return _reduce(values, left[:, None, :], right[None, :, :])

    def paired(self, left, right):
        """Aligned edge scores for the BCE audit."""
        dots = self.vectors[left] @ self.vectors[right].transpose(0, 2, 1)
        return _reduce(dots, left, right)


def torch_maxsim(a, b, valid_a, valid_b):
    """Batched symmetric MaxSim over nonempty, padded, normalized selections."""
    import torch
    pairwise = torch.bmm(a, b.transpose(1, 2))
    valid = valid_a.unsqueeze(2) & valid_b.unsqueeze(1)
    pairwise = pairwise.masked_fill(~valid, -torch.inf)
    rows = pairwise.amax(2).masked_fill(~valid_a, 0.)
    cols = pairwise.amax(1).masked_fill(~valid_b, 0.)
    return .5 * (rows.sum(1) / valid_a.sum(1) + cols.sum(1) / valid_b.sum(1))
