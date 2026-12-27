"""Learning rate against number of trees, chosen on validation, scored on test."""

import time
from typing import Any

import xgboost as xgb

from ..metrics import rmse
from .base import Experiment, three_way

LEARNING_RATES = (1.0, 0.3, 0.1, 0.03)


class Shrinkage(Experiment):
    name = "04_shrinkage"

    def run(self) -> dict[str, Any]:
        data = self._data.california()
        runs, curves = [], {}
        for seed in range(5):
            train, valid, test = three_way(data, seed)
            for eta in LEARNING_RATES:
                log: dict[str, Any] = {}
                start = time.perf_counter()
                booster = xgb.train({"eta": eta, "max_depth": 6, "nthread": self._threads},
                                    train, 6000, evals=[(valid, "valid")], evals_result=log,
                                    early_stopping_rounds=100, verbose_eval=False)
                seconds = time.perf_counter() - start
                trees = booster.best_iteration + 1
                prediction = booster.predict(test, iteration_range=(0, trees))
                runs.append({"eta": eta, "seed": seed, "best_rounds": trees, "seconds": seconds,
                             "test_rmse": rmse(test.get_label(), prediction)})
                if seed == 0:
                    curves[str(eta)] = log["valid"]["rmse"]
        return {"runs": runs, "seed0_validation_curves": curves}
