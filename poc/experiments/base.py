"""The contract every experiment follows."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import xgboost as xgb

from ..data import Dataset, DataSource


class Experiment(ABC):
    """Asks one question. Knows nothing about files, charts or the command line."""

    name: ClassVar[str]  # also the name of the results file

    def __init__(self, data: DataSource, threads: int) -> None:
        self._data, self._threads = data, threads

    @abstractmethod
    def run(self) -> Any:
        """Return JSON-friendly results."""


def three_way(data: Dataset, seed: int) -> tuple[xgb.DMatrix, xgb.DMatrix, xgb.DMatrix]:
    """60% train, 20% validation for early stopping, 20% test."""
    n = len(data.X)
    order = np.random.default_rng(seed).permutation(n)
    train, valid, test = (
        xgb.DMatrix(data.X.iloc[rows], data.y.iloc[rows], enable_categorical=True)
        for rows in np.split(order, [int(n * 0.6), int(n * 0.8)]))
    return train, valid, test
