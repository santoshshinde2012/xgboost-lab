"""Fraud at 1 in 578. Train on the past, test on the future."""

from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from ..metrics import logloss
from .base import Experiment

SEEDS = 5


class Imbalance(Experiment):
    name = "09_imbalance"

    def run(self) -> dict[str, Any]:
        data = self._data.creditcard()
        X, y, n = data.X.drop(columns="Time"), data.y, len(data.X)
        train, valid, test = np.split(np.arange(n), [int(n * 0.6), int(n * 0.8)])
        ratio = float((y.iloc[train] == 0).sum() / (y.iloc[train] == 1).sum())
        variants: dict[str, dict[str, float]] = {
            "plain": {}, "weighted": {"scale_pos_weight": ratio},
            "delta_step": {"max_delta_step": 1}}
        truth = y.iloc[test].to_numpy()
        runs = []
        predictions: dict[str, list[np.ndarray]] = {name: [] for name in variants}
        for seed in range(SEEDS):
            for name, extra in variants.items():
                model = xgb.XGBClassifier(
                    n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8,
                    colsample_bytree=0.8, eval_metric="aucpr", early_stopping_rounds=50,
                    random_state=seed, n_jobs=self._threads, **extra)
                model.fit(X.iloc[train], y.iloc[train],
                          eval_set=[(X.iloc[valid], y.iloc[valid])], verbose=False)
                p = model.predict_proba(X.iloc[test])[:, 1].astype(float)
                predictions[name].append(p)
                runs.append({"seed": seed, "variant": name, "trees": model.best_iteration + 1,
                             **_describe(truth, p)})
        # Compare fairly: let the normal model flag as many payments as the weighted one does
        # at a 0.5 cutoff, by lowering its cutoff.
        matched = round(float(np.mean([r["flagged_at_half"] for r in runs
                                       if r["variant"] == "weighted"])))
        for run in runs:
            riskiest = np.argsort(-predictions[run["variant"]][run["seed"]])
            run["caught_in_matched_alerts"] = int(truth[riskiest[:matched]].sum())
        average = {name: np.mean(p, axis=0) for name, p in predictions.items()}
        return {"scale_pos_weight": ratio, "test_rows": len(truth), "test_frauds": truth.sum(),
                "matched_alerts": matched,
                "runs": runs, "ap_weighted_minus_plain_ci95": _bootstrap_gap(
                    truth, average["weighted"], average["plain"])}


def _describe(truth: np.ndarray, p: np.ndarray) -> dict[str, float]:
    riskiest = np.argsort(-p)
    flagged = p >= 0.5
    return {"average_precision": average_precision_score(truth, p),
            "roc_auc": roc_auc_score(truth, p), "log_loss": logloss(truth, p),
            "expected_frauds": p.sum(), "caught_at_half": truth[flagged].sum(),
            "flagged_at_half": flagged.sum(), "caught_in_top_100": truth[riskiest[:100]].sum(),
            }


def _bootstrap_gap(truth: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """95% interval for the difference in average precision, resampling each class."""
    rng = np.random.default_rng(0)
    positives, negatives = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    gaps = []
    for _ in range(500):
        rows = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        gaps.append(average_precision_score(truth[rows], a[rows])
                    - average_precision_score(truth[rows], b[rows]))
    return np.percentile(gaps, [2.5, 97.5])

