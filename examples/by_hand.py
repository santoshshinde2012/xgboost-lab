"""Watch boosting work on six houses. Run it with: python examples/by_hand.py

This uses our own small version of XGBoost from poc/booster, so you can open the code
and see where each printed number comes from.
"""

from poc.booster import ScratchBooster, SquaredError
from poc.experiments.gamma import HOUSE_AREAS, HOUSE_PRICES

start = HOUSE_PRICES.mean()
print("Real prices:           ", HOUSE_PRICES.tolist())
print("Start with the average:", [float(start)] * len(HOUSE_PRICES))

for rounds in (1, 2, 3):
    # max_depth=1 means each tree asks one question.
    # eta=1.0 means we apply each tree's full correction, to keep the numbers easy to follow.
    booster = ScratchBooster.exact(SquaredError(), n_rounds=rounds, eta=1.0, max_depth=1,
                                   base_margin=start).fit(HOUSE_AREAS, HOUSE_PRICES)
    split = booster.trees[-1].split
    assert split is not None  # with these numbers, every tree finds a question to ask
    print(f"\nTree {rounds} asks: is the area below {split.threshold:g} square meters?")
    print("Predictions are now:   ", booster.predict_margin(HOUSE_AREAS).round(2).tolist())
