"""The interface every compared model implements, and the shared search space."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..data import Dataset
from .task import Task


@dataclass(frozen=True)
class Config:
    """One random draw. Each model reads the entries that apply to it."""

    learning_rate: float
    leaves: int
    min_leaf: int
    l2: float
    columns: float
    forest_leaf: int
    forest_columns: float
    linear_strength: float


def draw_config(rng: np.random.Generator) -> Config:
    return Config(
        learning_rate=10 ** rng.uniform(-1.7, -0.7), leaves=int(2 ** rng.uniform(3, 7)),
        min_leaf=int(rng.integers(5, 60)), l2=10 ** rng.uniform(-2, 1),
        columns=rng.uniform(0.5, 1.0), forest_leaf=int(rng.integers(1, 15)),
        forest_columns=rng.uniform(0.2, 1.0), linear_strength=10 ** rng.uniform(-3, 3))


@dataclass(frozen=True)
class FittedModel:
    estimator: Any
    task: Task
    prepare: Callable[[pd.DataFrame], pd.DataFrame]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.task.predict(self.estimator, self.prepare(X))


@dataclass(frozen=True)
class Trial:
    """A model fitted during tuning, and how many trees early stopping chose."""

    model: FittedModel
    rounds: int | None = None


class TabularModel(ABC):
    label: ClassVar[str]

    def __init__(self, task: Task, seed: int) -> None:
        self._task, self._seed = task, seed

    @abstractmethod
    def fit_defaults(self, train: Dataset) -> FittedModel:
        """Fit with the library's own defaults."""

    @abstractmethod
    def fit_trial(self, config: Config, train: Dataset, valid: Dataset) -> Trial:
        """Fit one tuning candidate. `valid` may be used for early stopping only."""

    @abstractmethod
    def refit(self, config: Config, rounds: int | None, train: Dataset) -> FittedModel:
        """Fit the winning candidate again on all the data available for training."""

    def prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Put the features in the form this library expects."""
        return X

    def _fitted(self, estimator: Any) -> FittedModel:
        return FittedModel(estimator, self._task, self.prepare)
