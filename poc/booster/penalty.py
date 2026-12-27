"""The two formulas for the split gain and the leaf weight. Everything else rests on them."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Penalty:
    """The settings that keep a tree careful.

    reg_lambda        shrinks corrections, most of all for groups with little evidence
    gamma             the smallest gain a split must reach
    min_child_weight  the least evidence a group may have

    For experts: scores use the library's internal scale, G^2 / (H + lambda), which is twice
    the "1/2 [...]" gain in the paper's equation 7. `gamma` is on that same scale.
    """

    reg_lambda: float = 1.0
    gamma: float = 0.0
    min_child_weight: float = 1.0

    def leaf_weight(self, grad: float, hess: float) -> float:
        """The correction for a group: -G / (H + lambda)."""
        return -grad / (hess + self.reg_lambda)

    def score(self, grad: ArrayLike, hess: ArrayLike) -> NDArray[np.float64]:
        """How good a group is: G * G / (H + lambda)."""
        g, h = np.asarray(grad, dtype=float), np.asarray(hess, dtype=float)
        return g * g / (h + self.reg_lambda)

    def allows(self, hess: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Whether a group with this much evidence is big enough to exist."""
        return (hess >= self.min_child_weight) & (hess > 0)
