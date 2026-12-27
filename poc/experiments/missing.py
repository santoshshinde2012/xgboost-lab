"""Learned default directions against imputation, for two reasons a value goes missing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from ..data import Dataset
from ..models import Classification, Regression, Task
from .base import Experiment


@dataclass(frozen=True)
class Scenario:
    name: str
    data: Dataset
    column: str
    task: Task
    max_depth: int


class MissingValues(Experiment):
    name = "05_missing"

    def run(self) -> dict[str, Any]:
        scenarios = (
            Scenario("california", self._data.california(), "income", Regression(), 6),
            Scenario("adult", self._data.adult(), "age", Classification(), 4))
        runs = [row for s in scenarios for seed in range(10) for row in self._compare(s, seed)]
        return {"runs": runs, "never_missing_in_training": {
            "share_of_splits_defaulting_left": self._default_left_share()}}

    def _compare(self, s: Scenario, seed: int) -> list[dict[str, Any]]:
        X, y = s.data.X, s.data.y
        rng = np.random.default_rng(seed)
        train, test = np.split(rng.permutation(len(X)), [int(len(X) * 0.8)])
        # High values are likelier to hide: 60% at the very top, close to 0% at the bottom.
        hide_chance: dict[str, Any] = {"random": 0.3,
                                       "informative": 0.6 * X[s.column].rank(pct=True).to_numpy()}
        rows = []
        for kind, chance in hide_chance.items():
            gone = rng.random(len(X)) < chance
            for method, table in _treatments(X, s.column, gone, train).items():
                model = s.task.choose(xgb.XGBRegressor, xgb.XGBClassifier)(
                    n_estimators=300, learning_rate=0.1, max_depth=s.max_depth,
                    n_jobs=self._threads).fit(table.iloc[train], y.iloc[train])
                rows.append({"data": s.name, "column": s.column, "seed": seed, "kind": kind,
                             "method": method, "missing_share": gone.mean(),
                             "score": s.task.loss(y.iloc[test],
                                                  s.task.predict(model, table.iloc[test]))})
        return rows

    def _default_left_share(self) -> float:
        """Which way does a gap go if training never contained one?"""
        data = self._data.california()
        model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.1, n_jobs=self._threads)
        table = model.fit(data.X, data.y).get_booster().trees_to_dataframe()
        splits = table[table.Feature != "Leaf"]
        return float((splits.Missing == splits.Yes).mean())


def _treatments(X: pd.DataFrame, column: str, gone: np.ndarray,
                train: np.ndarray) -> dict[str, pd.DataFrame]:
    native = X.assign(**{column: X[column].astype(float).mask(gone)})
    filled = native.fillna({column: native[column].iloc[train].median()})
    return {"native": native, "median": filled,
            "median_flag": filled.assign(was_missing=gone.astype(int))}
