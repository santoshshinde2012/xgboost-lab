"""Building one tree: growing it, trimming it, and using it to predict."""

from dataclasses import dataclass

import numpy as np

from .objectives import Array
from .penalty import Penalty
from .splitting import FeatureMatrix, Rows, Split, SplitFinder


@dataclass
class Node:
    """A point in the tree: either a question with two branches, or a leaf with a value."""

    weight: float
    split: Split | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.split is None

    def predict(self, X: Array) -> Array:
        out = np.empty(len(X))
        self._fill(X, np.arange(len(X)), out)
        return out

    def _fill(self, X: Array, rows: Rows, out: Array) -> None:
        if self.split is None or self.left is None or self.right is None:
            out[rows] = self.weight
            return
        left = self.split.goes_left(X, rows)
        self.left._fill(X, rows[left], out)
        self.right._fill(X, rows[~left], out)


class TreeGrower:
    """Split again and again until max_depth, then trim weak splits from the bottom up."""

    def __init__(self, finder: SplitFinder, penalty: Penalty, max_depth: int) -> None:
        self._finder, self._penalty, self._max_depth = finder, penalty, max_depth

    def grow(self, X: FeatureMatrix, g: Array, h: Array) -> Node:
        tree = self._grow(X, g, h, np.arange(len(g)), depth=0)
        prune(tree, self._penalty.gamma)
        return tree

    def _grow(self, X: FeatureMatrix, g: Array, h: Array, rows: Rows, depth: int) -> Node:
        node = Node(self._penalty.leaf_weight(g[rows].sum(), h[rows].sum()))
        if depth < self._max_depth and (split := self._finder.find(X, g, h, rows)):
            left = split.goes_left(X.values, rows)
            node.split = split
            node.left = self._grow(X, g, h, rows[left], depth + 1)
            node.right = self._grow(X, g, h, rows[~left], depth + 1)
        return node


def prune(node: Node, gamma: float) -> None:
    """Remove splits that earn less than gamma, once everything below them is a leaf."""
    if node.split is None or node.left is None or node.right is None:
        return
    prune(node.left, gamma)
    prune(node.right, gamma)
    if node.left.is_leaf and node.right.is_leaf and node.split.gain < gamma:
        node.split = node.left = node.right = None
