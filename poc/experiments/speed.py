"""Training time by tree method, then accuracy against histogram size."""

import time
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split

from ..metrics import rmse
from .base import Experiment

ROW_COUNTS = (10_000, 30_000, 100_000, 284_807)
BIN_COUNTS = (4, 16, 64, 256, 1024)


class Speed(Experiment):
    name = "07_speed"

    def run(self) -> dict[str, Any]:
        return {"times": self._times(), "bins": self._bins()}

    def _times(self) -> list[dict[str, Any]]:
        data = self._data.creditcard()
        X, y = data.X.to_numpy(np.float32), data.y.to_numpy()
        order = np.random.default_rng(0).permutation(len(X))
        rows = []
        for n in ROW_COUNTS:
            for method in ("exact", "approx", "hist"):
                seconds = [self._time_once(X[order[:n]], y[order[:n]], method) for _ in range(3)]
                rows.append({"rows": n, "method": method, "median_s": np.median(seconds),
                             "runs_s": seconds})
        return rows

    def _time_once(self, X: np.ndarray, y: np.ndarray, method: str) -> float:
        fresh = xgb.DMatrix(X, y)  # nothing cached, so sorting and sketching are counted
        start = time.perf_counter()
        xgb.train({"tree_method": method, "objective": "binary:logistic", "max_depth": 6,
                   "nthread": self._threads}, fresh, 50)
        return time.perf_counter() - start

    def _bins(self) -> list[dict[str, Any]]:
        data = self._data.california()
        settings: dict[str, dict[str, Any]] = {str(b): {"max_bin": b} for b in BIN_COUNTS}
        settings["exact"] = {"tree_method": "exact"}
        rows = []
        for seed in range(10):
            X, X_test, y, y_test = train_test_split(data.X, data.y, test_size=0.2,
                                                    random_state=seed)
            for label, setting in settings.items():
                model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.1,
                                         n_jobs=self._threads, **setting).fit(X, y)
                rows.append({"seed": seed, "max_bin": label,
                             "rmse": rmse(y_test, model.predict(X_test))})
        return rows
