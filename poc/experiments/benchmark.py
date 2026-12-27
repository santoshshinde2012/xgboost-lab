"""Six kinds of model, with defaults and with an equal tuning budget."""

import logging
import os
from concurrent.futures import Future, ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ..data import Dataset
from ..models import (
    ALL_MODELS,
    Classification,
    Config,
    FittedModel,
    Regression,
    TabularModel,
    Task,
    draw_config,
)
from .base import Experiment

SPLITS = 5
CONFIGS = 20
log = logging.getLogger(__name__)


class Benchmark(Experiment):
    name = "08_benchmark"

    def run(self) -> dict[str, Any]:
        """Run every split in its own single-threaded process."""
        os.environ["OMP_NUM_THREADS"] = "1"
        datasets: dict[str, tuple[Dataset, Task]] = {
            "california": (self._data.california(), Regression()),
            "adult": (self._data.adult(), Classification())}
        with ProcessPoolExecutor(self._threads, mp_context=get_context("spawn")) as pool:
            jobs = {name: [pool.submit(evaluate_split, data, task, seed) for seed in range(SPLITS)]
                    for name, (data, task) in datasets.items()}
            for name, split_jobs in jobs.items():
                for seed, job in enumerate(split_jobs):
                    job.add_done_callback(partial(_report, name, seed))
            return {name: {"metric": datasets[name][1].metric,
                           "runs": [row for job in split_jobs for row in job.result()]}
                    for name, split_jobs in jobs.items()}


def _report(name: str, seed: int, job: Future[Any]) -> None:
    log.info("%s split %d of %d %s", name, seed + 1, SPLITS,
             "failed" if job.cancelled() or job.exception() else "done")


def evaluate_split(data: Dataset, task: Task, seed: int,
                   models: tuple[type[TabularModel], ...] = ALL_MODELS,
                   n_configs: int = CONFIGS) -> list[dict[str, Any]]:
    """Score every model on one train/validation/test split."""
    threadpool_limits(1)
    everything = np.arange(len(data.X))
    known, test = train_test_split(everything, test_size=0.2, random_state=seed,
                                   stratify=task.stratify(data.y))
    train, valid = train_test_split(known, test_size=0.2, random_state=seed,
                                    stratify=task.stratify(data.y.iloc[known]))
    rng = np.random.default_rng(1000 + seed)
    configs = [draw_config(rng) for _ in range(n_configs)]  # the same draws for every model
    rows = []
    for model_type in models:
        model = model_type(task, seed)
        fitted = {
            "defaults": model.fit_defaults(_take(data, known)),
            "tuned": _tune(model, task, configs, _take(data, train), _take(data, valid),
                           _take(data, known))}
        for how, predictor in fitted.items():
            held_out = _take(data, test)
            scores = task.scores(held_out.y, predictor.predict(held_out.X))
            rows.append({"seed": seed, "model": model.label, "setup": how, **scores})
    return rows


def _tune(model: TabularModel, task: Task, configs: list[Config], train: Dataset, valid: Dataset,
          known: Dataset) -> FittedModel:
    """Judge candidates on validation, then refit the winner on train plus validation.

    The refit means tuned and default models learn from the same rows.
    """
    def judge(config: Config) -> tuple[float, int | None]:
        trial = model.fit_trial(config, train, valid)
        return task.loss(valid.y, trial.model.predict(valid.X)), trial.rounds

    results = [(judge(config), config) for config in configs]
    (_, rounds), best = min(results, key=lambda result: result[0][0])
    return model.refit(best, rounds, known)


def _take(data: Dataset, rows: np.ndarray) -> Dataset:
    return Dataset(data.X.iloc[rows], data.y.iloc[rows])
