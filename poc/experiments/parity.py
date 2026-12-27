"""Do our predictions match XGBoost's exact method on rows neither has seen?"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xgboost as xgb

from ..booster import LogLoss, Objective, ScratchBooster, SquaredError
from ..booster.objectives import Array
from .base import Experiment

ROUNDS = 30


@dataclass(frozen=True)
class Case:
    name: str
    X: Array
    y: Array
    objective: Objective
    xgb_objective: str
    base_score: float  # on the prediction scale, as XGBoost takes it
    base_margin: float  # the same value on the margin scale
    settings: dict[str, float] = field(default_factory=dict)


class Parity(Experiment):
    name = "01_parity"

    def run(self) -> list[dict[str, Any]]:
        return [self._compare(case) for case in self._cases()]

    def _cases(self) -> list[Case]:
        data = self._data.california()
        X, value = data.X.to_numpy(float, copy=True), data.y.to_numpy(float)
        rng = np.random.default_rng(0)
        self._order = rng.permutation(len(X))
        holes = np.where(rng.random(X.shape) < 0.2, np.nan, X)
        costly = (value > 2).astype(float)
        squared = (SquaredError(), "reg:squarederror", 2.0, 2.0)
        logistic = (LogLoss(), "binary:logistic", 0.5, 0.0)
        return [
            Case("Squared error", X, value, *squared),
            Case("Squared error, gamma=5, lambda=3", X, value, *squared,
                 {"gamma": 5.0, "reg_lambda": 3.0}),
            Case("Squared error, 20% of cells missing", holes, value, *squared),
            Case("Log loss", X, costly, *logistic),
            Case("Log loss, 20% missing, gamma=1", holes, costly, *logistic, {"gamma": 1.0})]

    def _compare(self, case: Case) -> dict[str, Any]:
        train, test = self._order[:4000], self._order[4000:8000]
        shared: dict[str, Any] = {"eta": 0.3, "max_depth": 4, "reg_lambda": 1.0, "gamma": 0.0,
                                  "min_child_weight": 1.0, **case.settings}
        ours = ScratchBooster.exact(case.objective, n_rounds=ROUNDS,
                                    base_margin=case.base_margin, **shared)
        ours.fit(case.X[train], case.y[train])
        theirs = xgb.train(
            {**shared, "objective": case.xgb_objective, "tree_method": "exact",
             "base_score": case.base_score, "nthread": self._threads},
            xgb.DMatrix(case.X[train], case.y[train]), ROUNDS)
        gap = np.abs(ours.predict_margin(case.X[test])
                     - theirs.predict(xgb.DMatrix(case.X[test]), output_margin=True))
        return {"case": case.name, "trees": ROUNDS, "test_rows": len(test),
                "max_abs_gap": gap.max(), "mean_abs_gap": gap.mean()}
