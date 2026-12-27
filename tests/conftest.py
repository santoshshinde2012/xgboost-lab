"""A small in-memory stand-in for the public datasets, so tests need no download."""

import numpy as np
import pandas as pd
import pytest

from poc.data import Dataset


class FakeData:
    def __init__(self, rows: int = 600) -> None:
        self._rows = rows

    def california(self) -> Dataset:
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(self._rows, 3)), columns=["income", "age", "rooms"])
        return Dataset(X, 2 + X.income + 0.5 * X.age * X.rooms)

    def adult(self) -> Dataset:
        rng = np.random.default_rng(1)
        job = pd.Series(rng.choice(["a", "b", None], self._rows)).astype("category")
        X = pd.DataFrame({"age": rng.normal(size=self._rows), "job": job})
        signal = X.age + (job == "a") + 0.3 * rng.normal(size=self._rows)
        return Dataset(X, (signal > 0.5).astype(int))

    def creditcard(self) -> Dataset:
        raise NotImplementedError


@pytest.fixture
def fake_data() -> FakeData:
    return FakeData()
