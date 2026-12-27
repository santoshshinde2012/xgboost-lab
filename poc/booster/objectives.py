"""Ways to measure how wrong a prediction is.

The booster needs two numbers for every row:

g (the gradient)  which way the prediction should move, and how strongly
h (the Hessian)   how much evidence the row provides

A "margin" is the model's raw output. For prices it is the prediction itself. For yes-or-no
questions it is a score that is turned into a probability between 0 and 1.
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class Objective(Protocol):
    """Any loss that can report its slope and curvature at the current prediction."""

    def gradients(self, y: Array, margin: Array) -> tuple[Array, Array]:
        """Return the gradient g and Hessian h of the loss for every row."""
        ...


class SquaredError:
    """For predicting numbers. The loss is 1/2 (margin - y)^2.

    g is simply "prediction minus answer", and every row counts as 1.
    """

    def gradients(self, y: Array, margin: Array) -> tuple[Array, Array]:
        return margin - y, np.ones_like(margin)


class LogLoss:
    """For yes-or-no questions, where y is 1 or 0. Known as binary log loss."""

    def gradients(self, y: Array, margin: Array) -> tuple[Array, Array]:
        p = 1.0 / (1.0 + np.exp(-margin))  # the predicted probability of "yes"
        return p - y, np.maximum(p * (1.0 - p), 1e-16)
