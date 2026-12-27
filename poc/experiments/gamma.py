"""Where exactly does gamma remove a split, and does the tree method matter?"""

from typing import Any

import numpy as np
import xgboost as xgb

from ..booster.objectives import Array
from ..metrics import rmse
from .base import Experiment

METHODS = ("exact", "hist")
HOUSE_AREAS = np.array([[50.], [60.], [70.], [100.], [110.], [120.]])
HOUSE_PRICES = np.array([10., 12., 11., 20., 22., 21.])


class Gamma(Experiment):
    name = "02_gamma"

    def run(self) -> dict[str, Any]:
        return {**self._houses(), **self._xor()}

    def _houses(self) -> dict[str, Any]:
        X, y = HOUSE_AREAS, HOUSE_PRICES
        base = float(y.mean())
        g = base - y
        GL, GR, HL, HR, lam = g[:3].sum(), g[3:].sum(), 3.0, 3.0, 1.0
        textbook = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam)
                          - (GL + GR)**2 / (HL + HR + lam))
        table = _one_tree(X, y, "exact", 0.0, 1, base).trees_to_dataframe()
        return {"GL": GL, "GR": GR, "HL": HL, "HR": HR, "base": base,
                "textbook_gain_with_half": textbook, "library_reported_gain": table.Gain.iloc[0],
                "library_threshold": table.Split.iloc[0],
                "library_leaves": table.Gain.iloc[1:].tolist(),
                "largest_gamma_that_keeps_split": {
                    method: _largest_gamma(X, y, method, base) for method in METHODS}}

    def _xor(self) -> dict[str, Any]:
        """The first split is nearly worthless, the splits below it are excellent."""
        X = np.random.default_rng(0).integers(0, 2, (400, 2)).astype(float)
        y = np.logical_xor(X[:, 0], X[:, 1]).astype(float)
        outcome = {}
        for method in METHODS:
            tree = _one_tree(X, y, method, 5.0, 2, 0.5)
            outcome[method] = {"splits_kept": _count_splits(tree),
                               "train_rmse": rmse(y, tree.predict(xgb.DMatrix(X)))}
        table = _one_tree(X, y, "exact", 0.0, 2, 0.5).trees_to_dataframe()
        gains = table[table.Feature != "Leaf"][["ID", "Feature", "Gain"]]
        return {"xor_gamma_5": outcome, "xor_gains": gains.to_dict("records")}


def _one_tree(X: Array, y: Array, method: str, gamma: float, depth: int,
              base: float) -> xgb.Booster:
    return xgb.train({"max_depth": depth, "eta": 1.0, "lambda": 1.0, "gamma": gamma,
                      "tree_method": method, "base_score": base, "min_child_weight": 0},
                     xgb.DMatrix(X, y), 1)


def _count_splits(booster: xgb.Booster) -> int:
    return int((booster.trees_to_dataframe().Feature != "Leaf").sum())


def _largest_gamma(X: Array, y: Array, method: str, base: float) -> float:
    """Bisect for the largest gamma that still keeps the split."""
    low, high = 0.0, 1000.0
    for _ in range(60):
        middle = (low + high) / 2
        if _count_splits(_one_tree(X, y, method, middle, 1, base)):
            low = middle
        else:
            high = middle
    return low
