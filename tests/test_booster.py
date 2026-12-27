import numpy as np
import pytest
import xgboost as xgb

from poc.booster import ExactSplitFinder, LogLoss, Penalty, ScratchBooster, SquaredError, TreeGrower
from poc.experiments.gamma import HOUSE_AREAS, HOUSE_PRICES


def one_split(gamma: float = 0.0) -> ScratchBooster:
    booster = ScratchBooster.exact(SquaredError(), n_rounds=1, eta=1.0, max_depth=1,
                                   base_margin=16.0, gamma=gamma)
    return booster.fit(HOUSE_AREAS, HOUSE_PRICES)


def test_worked_example_by_hand():
    booster = one_split()
    root = booster.trees[0]
    assert (root.split.threshold, root.split.gain) == (85.0, 112.5)
    assert (root.left.weight, root.right.weight) == (-3.75, 3.75)
    assert booster.predict_margin([[55.0], [115.0]]).tolist() == [12.25, 19.75]


@pytest.mark.parametrize("n", [1, 10, 100])
def test_lambda_holds_back_small_leaves_most(n):
    booster = ScratchBooster.exact(SquaredError(), n_rounds=1, eta=1.0, max_depth=1)
    booster.fit(np.zeros((n, 1)), np.full(n, 8.0))
    assert booster.trees[0].weight == pytest.approx(8 * n / (n + 1))


def test_gamma_is_compared_with_twice_the_textbook_gain():
    assert not one_split(gamma=112.4).trees[0].is_leaf  # the textbook gain is only 56.25
    assert one_split(gamma=112.6).trees[0].is_leaf


@pytest.mark.parametrize(("probability", "rows_needed"), [(0.5, 4), (0.01, 102)])
def test_min_child_weight_counts_certainty_not_rows(probability, rows_needed):
    margin = np.log(probability / (1 - probability))
    for rows, allowed in ((rows_needed, True), (rows_needed - 1, False)):
        _, h = LogLoss().gradients(np.zeros(rows), np.full(rows, margin))
        assert Penalty().allows(np.array([h.sum() + 1e-12]))[0] == allowed


def test_any_loss_works_if_it_supplies_gradients():
    class DoubledSquaredError:
        def gradients(self, y, margin):
            return 2 * (margin - y), np.full_like(margin, 2.0)

    penalty = Penalty(reg_lambda=0)
    grower = TreeGrower(ExactSplitFinder(penalty), penalty, max_depth=1)
    booster = ScratchBooster(DoubledSquaredError(), grower, n_rounds=1, eta=1.0)
    booster.fit(HOUSE_AREAS, HOUSE_PRICES)
    assert booster.predict_margin(HOUSE_AREAS).tolist() == pytest.approx([11] * 3 + [21] * 3)


@pytest.mark.parametrize("extra", [{}, {"gamma": 2.0, "reg_lambda": 5.0, "min_child_weight": 8.0}])
@pytest.mark.parametrize("missing", [0.0, 0.25])
@pytest.mark.parametrize(("objective", "name", "base_score"), [
    (SquaredError(), "reg:squarederror", 0.0), (LogLoss(), "binary:logistic", 0.5)])
def test_matches_xgboost_exact(objective, name, base_score, missing, extra):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(1500, 5))
    y = X[:, 0] * X[:, 1] + np.sin(2 * X[:, 2]) + rng.normal(scale=0.3, size=1500)
    if name == "binary:logistic":
        y = (y > 0).astype(float)
    X[rng.random(X.shape) < missing] = np.nan
    params = {"eta": 0.3, "max_depth": 4, "reg_lambda": 1.0, **extra}
    ours = ScratchBooster.exact(objective, n_rounds=15, **params).fit(X[:1000], y[:1000])
    theirs = xgb.train({**params, "objective": name, "tree_method": "exact",
                        "base_score": base_score}, xgb.DMatrix(X[:1000], y[:1000]), 15)
    np.testing.assert_allclose(ours.predict_margin(X[1000:]),
                               theirs.predict(xgb.DMatrix(X[1000:]), output_margin=True),
                               atol=1e-4)
