"""One adapter per library, all answering to the same small interface."""

from .base import Config, FittedModel, TabularModel, Trial, draw_config
from .boosters import CatBoostModel, HistGradientBoostingModel, LightGBMModel, XGBoostModel
from .simple import ForestModel, LinearModel
from .task import Classification, Regression, Task

ALL_MODELS: tuple[type[TabularModel], ...] = (
    LinearModel, ForestModel, XGBoostModel, LightGBMModel, CatBoostModel,
    HistGradientBoostingModel)

__all__ = ["ALL_MODELS", "Classification", "Config", "FittedModel", "Regression", "TabularModel",
           "Task", "Trial", "draw_config"]
