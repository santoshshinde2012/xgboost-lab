"""The two simpler models the boosting libraries have to beat."""

from typing import Any

import numpy as np
from sklearn.compose import make_column_selector as columns
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from ..data import Dataset
from .base import Config, FittedModel, TabularModel, Trial

NUMERIC = columns(dtype_include=np.number)
CATEGORICAL = columns(dtype_include="category")


class LinearModel(TabularModel):
    label = "Linear model"

    def fit_defaults(self, train: Dataset) -> FittedModel:
        return self._fit(1.0, train)

    def fit_trial(self, config: Config, train: Dataset, valid: Dataset) -> Trial:
        return Trial(self._fit(config.linear_strength, train))

    def refit(self, config: Config, rounds: int | None, train: Dataset) -> FittedModel:
        return self._fit(config.linear_strength, train)

    def _fit(self, strength: float, train: Dataset) -> FittedModel:
        encode = make_column_transformer((StandardScaler(), NUMERIC),
                                         (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL))
        estimator = self._task.choose(Ridge(alpha=strength),
                                      LogisticRegression(alpha=1 / strength, max_iter=2000))
        return self._fitted(make_pipeline(encode, estimator).fit(train.X, train.y))


class ForestModel(TabularModel):
    label = "Random forest"
    TREES, TRIAL_TREES = 300, 60  # fewer trees rank the candidates well enough

    def fit_defaults(self, train: Dataset) -> FittedModel:
        return self._fit(train, self.TREES)

    def fit_trial(self, config: Config, train: Dataset, valid: Dataset) -> Trial:
        return Trial(self._fit(train, self.TRIAL_TREES, **self._settings(config)))

    def refit(self, config: Config, rounds: int | None, train: Dataset) -> FittedModel:
        return self._fit(train, self.TREES, **self._settings(config))

    @staticmethod
    def _settings(config: Config) -> dict[str, Any]:
        return {"min_samples_leaf": config.forest_leaf, "max_features": config.forest_columns}

    def _fit(self, train: Dataset, trees: int, **settings: Any) -> FittedModel:
        encode = make_column_transformer(
            (SimpleImputer(), NUMERIC),
            (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                            encoded_missing_value=-1), CATEGORICAL))
        estimator = self._task.choose(RandomForestRegressor, RandomForestClassifier)
        pipeline: Pipeline = make_pipeline(
            encode, estimator(trees, n_jobs=1, random_state=self._seed, **settings))
        return self._fitted(pipeline.fit(train.X, train.y))
