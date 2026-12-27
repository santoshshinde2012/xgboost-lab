"""Scores where lower is better."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import log_loss, mean_squared_error


def rmse(y: ArrayLike, prediction: ArrayLike) -> float:
    return float(np.sqrt(mean_squared_error(y, prediction)))


def logloss(y: ArrayLike, probability: ArrayLike) -> float:
    return float(log_loss(y, probability))
