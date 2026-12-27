"""What changes between predicting a number and predicting a probability."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, TypeVar

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..metrics import logloss, rmse

T = TypeVar("T")


class Task(ABC):
    metric: ClassVar[str]
    xgb_metric: ClassVar[str]
    hessian_per_row: ClassVar[float]  # turns a row count into min_child_weight

    @abstractmethod
    def choose(self, regressor: T, classifier: T) -> T:
        """Pick the estimator class that suits this task."""

    @abstractmethod
    def predict(self, estimator: Any, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def loss(self, y: pd.Series, prediction: np.ndarray) -> float: ...

    @abstractmethod
    def stratify(self, y: pd.Series) -> pd.Series | None: ...

    def scores(self, y: pd.Series, prediction: np.ndarray) -> dict[str, float]:
        return {"score": self.loss(y, prediction)}


class Regression(Task):
    metric = "RMSE"
    xgb_metric = "rmse"
    hessian_per_row = 1.0

    def choose(self, regressor: T, classifier: T) -> T:
        return regressor

    def predict(self, estimator: Any, X: pd.DataFrame) -> np.ndarray:
        return estimator.predict(X)

    def loss(self, y: pd.Series, prediction: np.ndarray) -> float:
        return rmse(y, prediction)

    def stratify(self, y: pd.Series) -> pd.Series | None:
        return None


class Classification(Task):
    metric = "log loss"
    xgb_metric = "logloss"
    hessian_per_row = 0.15  # a typical p(1-p) on the Adult data

    def choose(self, regressor: T, classifier: T) -> T:
        return classifier

    def predict(self, estimator: Any, X: pd.DataFrame) -> np.ndarray:
        return estimator.predict_proba(X)[:, 1]

    def loss(self, y: pd.Series, prediction: np.ndarray) -> float:
        return logloss(y, prediction)

    def stratify(self, y: pd.Series) -> pd.Series | None:
        return y

    def scores(self, y: pd.Series, prediction: np.ndarray) -> dict[str, float]:
        return {**super().scores(y, prediction), "auc": float(roc_auc_score(y, prediction))}
