"""The boosting loop: measure what is wrong, grow a tree to correct it, repeat."""

import numpy as np
from numpy.typing import ArrayLike

from .objectives import Array, Objective
from .penalty import Penalty
from .splitting import ExactSplitFinder, FeatureMatrix
from .tree import Node, TreeGrower


class ScratchBooster:
    """The whole model: a starting guess plus the corrections from every tree.

    objective    measures how wrong the predictions are
    grower       builds one tree
    n_rounds     how many trees to build
    eta          the learning rate, or how much of each correction to apply
    base_margin  the starting guess
    """

    def __init__(self, objective: Objective, grower: TreeGrower, n_rounds: int = 50,
                 eta: float = 0.3, base_margin: float = 0.0) -> None:
        self._objective, self._grower = objective, grower
        self._n_rounds, self._eta, self._base_margin = n_rounds, eta, base_margin
        self.trees: list[Node] = []

    @classmethod
    def exact(cls, objective: Objective, *, n_rounds: int = 50, eta: float = 0.3,
              max_depth: int = 6, base_margin: float = 0.0, reg_lambda: float = 1.0,
              gamma: float = 0.0, min_child_weight: float = 1.0) -> "ScratchBooster":
        """Wire up the exact greedy algorithm using XGBoost's parameter names."""
        penalty = Penalty(reg_lambda, gamma, min_child_weight)
        grower = TreeGrower(ExactSplitFinder(penalty), penalty, max_depth)
        return cls(objective, grower, n_rounds, eta, base_margin)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "ScratchBooster":
        matrix = FeatureMatrix.from_array(np.asarray(X, dtype=np.float64))
        target = np.asarray(y, dtype=np.float64)
        margin = np.full(len(target), self._base_margin)
        self.trees = []
        for _ in range(self._n_rounds):
            g, h = self._objective.gradients(target, margin)  # what is still wrong?
            tree = self._grower.grow(matrix, g, h)  # build a tree that corrects it
            self.trees.append(tree)
            margin += self._eta * tree.predict(matrix.values)  # apply part of the correction
        return self

    def predict_margin(self, X: ArrayLike) -> Array:
        values = np.asarray(X, dtype=np.float64)
        margin = np.full(len(values), self._base_margin)
        for tree in self.trees:
            margin += self._eta * tree.predict(values)
        return margin
