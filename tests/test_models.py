"""Every model adapter must honor the same contract."""

import numpy as np
import pytest

from poc.data import Dataset
from poc.experiments.benchmark import evaluate_split
from poc.models import ALL_MODELS, Classification, Regression, draw_config


@pytest.mark.parametrize("model_type", ALL_MODELS, ids=lambda m: m.label)
@pytest.mark.parametrize("kind", ["california", "adult"])
def test_model_contract(model_type, kind, fake_data):
    data = getattr(fake_data, kind)()
    task = Regression() if kind == "california" else Classification()
    train, valid = (Dataset(data.X.iloc[s], data.y.iloc[s]) for s in (slice(400), slice(400, 600)))
    before = train.X.copy()
    model, config = model_type(task, seed=0), draw_config(np.random.default_rng(3))

    trial = model.fit_trial(config, train, valid)
    guess = np.full(len(valid.y), train.y.mean())
    refitted = model.refit(config, trial.rounds, train)
    for fitted in (model.fit_defaults(train), trial.model, refitted):
        prediction = fitted.predict(valid.X)
        assert prediction.shape == (len(valid.X),)
        assert task.loss(valid.y, prediction) < task.loss(valid.y, guess)
    assert train.X.equals(before), "a model must not modify the caller's data"


def test_every_model_sees_the_same_draws():
    draws = [draw_config(np.random.default_rng(5)) for _ in range(2)]
    assert draws[0] == draws[1]


def test_benchmark_split_reports_both_setups(fake_data):
    rows = evaluate_split(fake_data.adult(), Classification(), seed=0, models=ALL_MODELS[:1],
                          n_configs=2)
    assert [r["setup"] for r in rows] == ["defaults", "tuned"]
    assert all(0 < r["score"] < 1 and 0.5 < r["auc"] < 1 for r in rows)
