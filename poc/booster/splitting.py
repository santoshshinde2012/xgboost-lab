"""Finding the best question to ask about a group of rows.

For each feature: put the rows in order, try a cut between every two neighbors, and score it.
Running totals make this quick: moving the cut by one row only adds that row's g and h.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .objectives import Array
from .penalty import Penalty

Rows = NDArray[np.intp]
MISSING_MARGIN = 1e-6  # XGBoost's kRtEps, used to separate "present" from "missing"
TIE_TOLERANCE = 1e-9  # a later candidate must win by more than rounding noise


@dataclass(frozen=True)
class FeatureMatrix:
    """Feature values, plus which columns have any gap in the training data."""

    values: Array
    has_missing: NDArray[np.bool_]

    @classmethod
    def from_array(cls, values: Array) -> "FeatureMatrix":
        return cls(values, np.isnan(values).any(axis=0))


@dataclass(frozen=True)
class Split:
    """One question: is this feature below the threshold? Yes goes left, no goes right."""

    feature: int
    threshold: float
    default_left: bool
    gain: float

    def goes_left(self, X: Array, rows: Rows) -> NDArray[np.bool_]:
        values = X[rows, self.feature]
        return np.where(np.isnan(values), self.default_left, values < self.threshold)


class SplitFinder(Protocol):
    """A split search. Swap in a histogram version without touching the tree code."""

    def find(self, X: FeatureMatrix, g: Array, h: Array, rows: Rows) -> Split | None: ...


class ExactSplitFinder:
    """Sort every feature, score every boundary, keep the largest gain."""

    def __init__(self, penalty: Penalty) -> None:
        self._penalty = penalty

    def find(self, X: FeatureMatrix, g: Array, h: Array, rows: Rows) -> Split | None:
        best: Split | None = None
        for feature in range(X.values.shape[1]):
            for candidate in self._candidates(X, g[rows], h[rows], rows, feature):
                if candidate.gain > (best.gain if best else 0.0) + TIE_TOLERANCE:
                    best = candidate
        return best

    def _candidates(self, X: FeatureMatrix, g: Array, h: Array, rows: Rows,
                    feature: int) -> list[Split]:
        """The best split of one feature for each direction missing rows can take."""
        column = X.values[rows, feature]
        present = ~np.isnan(column)
        if not present.any():
            return []
        # Put the rows in order, then keep running totals of g and h from left to right.
        order = np.argsort(column[present], kind="stable")
        values = column[present][order]
        left_g, left_h = np.cumsum(g[present][order]), np.cumsum(h[present][order])
        total_g, total_h = g.sum(), h.sum()
        missing_g, missing_h = total_g - left_g[-1], total_h - left_h[-1]

        # A cut is only possible between two different values, and goes halfway between them.
        cut = np.flatnonzero(values[1:] != values[:-1])
        thresholds = _midpoints(values[cut], values[cut + 1])
        # Rows with a gap can go right or left, so we try both and compare.
        # When this node holds no missing rows the two directions tie, and right stands.
        directions = (False, True) if X.has_missing[feature] else (True,)
        found = []
        for default_left in directions:
            GL = left_g[cut] + (missing_g if default_left else 0.0)
            HL = left_h[cut] + (missing_h if default_left else 0.0)
            cuts = thresholds
            if X.has_missing[feature]:  # one extra candidate: present versus missing
                edge = values[0] if default_left else values[-1]
                reach = abs(edge) + MISSING_MARGIN
                cuts = np.append(cuts, edge - reach if default_left else edge + reach)
                GL = np.append(GL, missing_g if default_left else left_g[-1])
                HL = np.append(HL, missing_h if default_left else left_h[-1])
            gains = self._gains(GL, HL, total_g, total_h)
            if gains.size and np.isfinite(gains.max()):
                k = int(np.argmax(gains))
                found.append(Split(feature, float(cuts[k]), default_left, float(gains[k])))
        return found

    def _gains(self, GL: Array, HL: Array, G: float, H: float) -> Array:
        """Score of the left group plus the right group, minus the group we started with."""
        score, allows = self._penalty.score, self._penalty.allows
        GR, HR = G - GL, H - HL
        return np.where(allows(HL) & allows(HR),
                        score(GL, HL) + score(GR, HR) - score(G, H), -np.inf)


def _midpoints(low: Array, high: Array) -> Array:
    """Halfway points in 32-bit precision, as the library computes them."""
    mid = (low.astype(np.float32) + high.astype(np.float32)) * np.float32(0.5)
    return np.where(mid == low, high, mid).astype(np.float64)
