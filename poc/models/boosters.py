"""Four boosting libraries. Same settings, four spellings."""

from abc import abstractmethod
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ..data import Dataset
from .base import Config, FittedModel, TabularModel, Trial

MAX_ROUNDS = 2000
PATIENCE = 50


class BoostingModel(TabularModel):
    """The shared recipe. A subclass says how its library is configured and stopped."""

    def fit_defaults(self, train: Dataset) -> FittedModel:
        return self._fit(self._estimator(), train)

    def fit_trial(self, config: Config, train: Dataset, valid: Dataset) -> Trial:
        ready = Dataset(self.prepare(train.X), train.y)
        judge = Dataset(self.prepare(valid.X), valid.y)
        estimator, rounds = self._fit_early(config, ready, judge)
        return Trial(self._fitted(estimator), rounds)

    def refit(self, config: Config, rounds: int | None, train: Dataset) -> FittedModel:
        return self._fit(self._estimator(**self._settings(config, rounds or MAX_ROUNDS)), train)

    def _fit(self, estimator: Any, train: Dataset) -> FittedModel:
        return self._fitted(estimator.fit(self.prepare(train.X), train.y))

    @abstractmethod
    def _estimator(self, **settings: Any) -> Any: ...

    @abstractmethod
    def _settings(self, config: Config, rounds: int) -> dict[str, Any]: ...

    @abstractmethod
    def _fit_early(self, config: Config, train: Dataset, valid: Dataset) -> tuple[Any, int]:
        """Fit with early stopping. Return the estimator and its best number of trees."""


class XGBoostModel(BoostingModel):
    label = "XGBoost"

    def _estimator(self, **settings: Any) -> Any:
        cls = self._task.choose(xgb.XGBRegressor, xgb.XGBClassifier)
        return cls(n_jobs=1, random_state=self._seed, **settings)

    def _settings(self, config: Config, rounds: int) -> dict[str, Any]:
        return {"learning_rate": config.learning_rate, "max_leaves": config.leaves,
                "max_depth": 0, "grow_policy": "lossguide",
                "min_child_weight": config.min_leaf * self._task.hessian_per_row,
                "reg_lambda": config.l2, "colsample_bynode": config.columns,
                "n_estimators": rounds, "eval_metric": self._task.xgb_metric}

    def _fit_early(self, config: Config, train: Dataset, valid: Dataset) -> tuple[Any, int]:
        model = self._estimator(**self._settings(config, MAX_ROUNDS),
                                early_stopping_rounds=PATIENCE)
        model.fit(train.X, train.y, eval_set=[(valid.X, valid.y)], verbose=False)
        return model, model.best_iteration + 1


class LightGBMModel(BoostingModel):
    label = "LightGBM"

    def _estimator(self, **settings: Any) -> Any:
        cls = self._task.choose(lgb.LGBMRegressor, lgb.LGBMClassifier)
        return cls(n_jobs=1, verbose=-1, random_state=self._seed, **settings)

    def _settings(self, config: Config, rounds: int) -> dict[str, Any]:
        return {"learning_rate": config.learning_rate, "num_leaves": config.leaves,
                "min_child_samples": config.min_leaf, "reg_lambda": config.l2,
                "feature_fraction_bynode": config.columns, "n_estimators": rounds}

    def _fit_early(self, config: Config, train: Dataset, valid: Dataset) -> tuple[Any, int]:
        model = self._estimator(**self._settings(config, MAX_ROUNDS))
        model.fit(train.X, train.y, eval_X=valid.X, eval_y=valid.y,
                  callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        return model, model.best_iteration_


class CatBoostModel(BoostingModel):
    label = "CatBoost"

    def prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """CatBoost wants categories as text, with gaps spelled out."""
        names = list(X.select_dtypes("category"))
        return X.astype({c: object for c in names}).fillna({c: "missing" for c in names})

    def _estimator(self, **settings: Any) -> Any:
        cls = self._task.choose(CatBoostRegressor, CatBoostClassifier)
        return cls(thread_count=1, verbose=False, allow_writing_files=False,
                   random_seed=self._seed, **settings)

    def _settings(self, config: Config, rounds: int) -> dict[str, Any]:
        # Its trees are symmetric, so depth stands in for the number of leaves.
        return {"learning_rate": config.learning_rate, "depth": round(np.log2(config.leaves)),
                "l2_leaf_reg": config.l2, "rsm": config.columns, "iterations": rounds}

    def _fit(self, estimator: Any, train: Dataset) -> FittedModel:
        X = self.prepare(train.X)
        return self._fitted(estimator.fit(X, train.y, cat_features=_text_columns(X)))

    def _fit_early(self, config: Config, train: Dataset, valid: Dataset) -> tuple[Any, int]:
        model = self._estimator(**self._settings(config, MAX_ROUNDS))
        model.fit(train.X, train.y, eval_set=(valid.X, valid.y), early_stopping_rounds=PATIENCE,
                  cat_features=_text_columns(train.X))
        return model, model.get_best_iteration() + 1


class HistGradientBoostingModel(BoostingModel):
    label = "sklearn HistGB"

    def _estimator(self, **settings: Any) -> Any:
        cls = self._task.choose(HistGradientBoostingRegressor, HistGradientBoostingClassifier)
        return cls(categorical_features="from_dtype", random_state=self._seed, **settings)

    def _settings(self, config: Config, rounds: int) -> dict[str, Any]:
        return {"learning_rate": config.learning_rate, "max_leaf_nodes": config.leaves,
                "min_samples_leaf": config.min_leaf, "l2_regularization": config.l2,
                "max_features": config.columns, "max_iter": rounds, "early_stopping": False}

    def _fit_early(self, config: Config, train: Dataset, valid: Dataset) -> tuple[Any, int]:
        settings = self._settings(config, MAX_ROUNDS) | {
            "early_stopping": True, "n_iter_no_change": PATIENCE}
        model = self._estimator(**settings).fit(train.X, train.y, X_val=valid.X, y_val=valid.y)
        stopped = model.n_iter_ < MAX_ROUNDS
        return model, max(1, model.n_iter_ - PATIENCE if stopped else model.n_iter_)


def _text_columns(X: pd.DataFrame) -> list[str]:
    return [str(c) for c in X.select_dtypes(exclude="number").columns]
