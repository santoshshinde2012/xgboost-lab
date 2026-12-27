"""What does a tree model predict beyond the range it was trained on?"""

from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LinearRegression

from .base import Experiment


class Extrapolation(Experiment):
    name = "06_extrapolation"

    def run(self) -> dict[str, Any]:
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 10, 2000)
        y = 3 * x + rng.normal(0, 1, 2000)
        grid = np.linspace(0, 15, 301)
        tree = xgb.XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=3,
                                n_jobs=self._threads).fit(x[:, None], y)
        line = LinearRegression().fit(x[:, None], y)
        return {"x": grid, "truth": 3 * grid, "xgboost": tree.predict(grid[:, None]),
                "linear": line.predict(grid[:, None])}
