"""Same loss, same trees, but one run is denied the second derivative."""

from typing import Any

import numpy as np
import xgboost as xgb

from ..booster import LogLoss
from ..data import Dataset
from ..metrics import logloss
from .base import Experiment, three_way

LARGEST_HESSIAN = 0.25  # the most p(1-p) can be, so the safe constant step


class Curvature(Experiment):
    name = "03_curvature"

    def run(self) -> dict[str, Any]:
        houses = self._data.california()
        datasets = {"adult": self._data.adult(),
                    "california_over_200k": Dataset(houses.X, (houses.y > 2).astype(int))}
        runs, curves = [], {}
        for name, data in datasets.items():
            for seed in range(5):
                parts = three_way(data, seed)
                for label in ("newton", "first_order"):
                    trees, score, curve = self._train(label == "newton", *parts)
                    runs.append({"data": name, "seed": seed, "curvature": label, "trees": trees,
                                 "test_log_loss": score})
                    if name == "adult" and seed == 0:
                        curves[label] = curve
        return {"runs": runs, "adult_seed0_validation_curves": curves}

    def _train(self, second_order: bool, train: xgb.DMatrix, valid: xgb.DMatrix,
               test: xgb.DMatrix) -> tuple[int, float, list[float]]:
        def objective(margin: np.ndarray, d: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
            g, h = LogLoss().gradients(d.get_label(), margin)
            return g, h if second_order else np.full_like(h, LARGEST_HESSIAN)

        log: dict[str, Any] = {}
        booster = xgb.train(
            {"max_depth": 4, "eta": 0.1, "lambda": 0, "min_child_weight": 1, "base_score": 0.0,
             "nthread": self._threads, "disable_default_eval_metric": 1},
            train, 5000, obj=objective, evals=[(valid, "valid")], evals_result=log,
            custom_metric=lambda margin, d: ("ll", _score(d, margin)),
            early_stopping_rounds=100, verbose_eval=False)
        trees = booster.best_iteration + 1
        margin = booster.predict(test, iteration_range=(0, trees), output_margin=True)
        return trees, _score(test, margin), log["valid"]["ll"]


def _score(d: xgb.DMatrix, margin: np.ndarray) -> float:
    return logloss(d.get_label(), 1 / (1 + np.exp(-margin.astype(float))))
