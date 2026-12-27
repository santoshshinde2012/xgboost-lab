"""Add a column of pure noise and see which importance measure notices."""

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from ..metrics import logloss
from .base import Experiment


class Importance(Experiment):
    name = "10_importance"

    def run(self) -> dict[str, Any]:
        data = self._data.adult()
        X = data.X.assign(pure_noise=np.random.default_rng(0).normal(size=len(data.X)))
        train, test, y_train, y_test = train_test_split(X, data.y, test_size=0.25, random_state=0,
                                                        stratify=data.y)
        model = xgb.XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                                  n_jobs=self._threads).fit(train, y_train)
        booster = model.get_booster()
        table = pd.DataFrame({kind: booster.get_score(importance_type=kind)
                              for kind in ("weight", "gain", "total_gain")})
        table = table.reindex(X.columns).fillna(0)
        shuffled = permutation_importance(model, test, y_test, scoring="neg_log_loss",
                                          n_repeats=10, random_state=0)
        table["permutation"] = shuffled.importances_mean
        table["permutation_sd"] = shuffled.importances_std
        return {"features": table.reset_index(names="feature").to_dict("records"),
                "test_log_loss": logloss(y_test, model.predict_proba(test)[:, 1])}
