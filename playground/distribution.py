"""Score the entire vocabulary. Break ties as torch.argmax does, by lowest token ID."""

import numpy as np
import torch

from .domain import Candidate, Step


class Distribution:
    def __init__(self, logits: torch.Tensor, tokens):
        if logits.ndim != 1 or logits.numel() < 5:
            raise RuntimeError("Expected one complete vocabulary vector.")
        self.tokens = tokens
        v = logits.detach().to(device="cpu", dtype=torch.float32)
        self.logits = v.numpy()
        if not np.isfinite(self.logits).all():
            raise RuntimeError("Non-finite model logits. Switch to float32 and retry.")
        self.winner = int(self.logits.argmax())
        # Stable full-vocabulary float32 softmax. Pairwise summation on the contiguous
        # axis avoids losing thousands of small tail terms to sequential rounding.
        weights = np.exp(self.logits - self.logits[self.winner])
        self.probs = weights / weights.sum(dtype=np.float32)
        self.total = float(self.probs.sum(dtype=np.float64))
        if abs(self.total - 1) > 1e-5:
            raise RuntimeError("Full-vocabulary probabilities failed normalization.")
        floor = np.partition(self.logits, -5)[-5]
        above = np.flatnonzero(self.logits > floor).tolist()
        above.sort(key=lambda i: (-self.logits[i], i))
        self.best = tuple(above + np.flatnonzero(self.logits == floor)[: 5 - len(above)].tolist())
        assert self.best[0] == self.winner

    def token(self, i: int) -> Candidate:
        value = self.logits[i]
        if i in self.best:
            rank = self.best.index(i) + 1
        else:
            rank = 1 + int((self.logits > value).sum()) + int((self.logits[:i] == value).sum())
        return Candidate(
            i,
            self.tokens.text(i),
            self.tokens.piece(i),
            i in self.tokens.special,
            rank,
            float(value),
            float(self.probs[i]),
        )

    def candidates(self, extra=()) -> tuple[Candidate, ...]:
        return tuple(sorted((self.token(i) for i in set(self.best).union(extra)), key=lambda c: c.rank))

    def gap(self, a: int, b: int) -> float:
        return float(self.logits[a]) - float(self.logits[b])

    def draw(self, settings, index):
        """Use a private per-position RNG so inspecting a step reproduces the draw."""
        if settings is None:
            return self.winner
        k = settings["top_k"] or len(self.logits)
        cutoff = np.partition(self.logits, -k)[-k]
        ids = np.flatnonzero(self.logits >= cutoff)
        ids = ids[np.argsort(-self.logits[ids], kind="stable")[:k]]
        logits = self.logits[ids].astype(np.float64)
        weights = np.exp((logits - logits[0]) / settings["temperature"])
        cdf = np.cumsum(weights)
        last = min(len(ids) - 1, np.searchsorted(cdf, settings["top_p"] * cdf[-1]))
        rng = np.random.default_rng([settings["seed"], index])
        return int(ids[min(last, np.searchsorted(cdf, rng.random() * cdf[last], side="right"))])

    def step(self, index: int, position: int, close_id: int | None = None) -> Step:
        return Step(
            index,
            position,
            self.winner,
            self.candidates(),
            self.gap(*self.best[:2]),
            self.total,
            float(self.probs[close_id]) if close_id is not None else None,
        )
