"""Registered experiments for this proof of concept. To add one, write a class and list it here."""

from .base import Experiment
from .benchmark import Benchmark
from .curvature import Curvature
from .extrapolation import Extrapolation
from .gamma import Gamma
from .imbalance import Imbalance
from .importance import Importance
from .missing import MissingValues
from .parity import Parity
from .shrinkage import Shrinkage
from .speed import Speed

ALL_EXPERIMENTS: tuple[type[Experiment], ...] = (
    Parity, Gamma, Curvature, Shrinkage, MissingValues, Extrapolation, Speed, Benchmark,
    Imbalance, Importance)

__all__ = ["ALL_EXPERIMENTS", "Experiment"]
