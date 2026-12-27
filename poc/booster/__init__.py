"""A small, readable version of XGBoost. Good order to read the files in:

1. penalty.py      the two formulas: how far to correct, and how good a group is
2. splitting.py    try every cut and keep the best one
3. tree.py         repeat that inside each new group, which gives a tree
4. boosting.py     add up many trees, each correcting what is still wrong
5. objectives.py   measure how wrong the predictions are

In the code, `g` and `h` are the error and the evidence of single rows. `G` and `H` are
their totals for a group of rows, as in the split-gain formula.
"""

from .boosting import ScratchBooster
from .objectives import LogLoss, Objective, SquaredError
from .penalty import Penalty
from .splitting import ExactSplitFinder, Split, SplitFinder
from .tree import TreeGrower

__all__ = ["ExactSplitFinder", "LogLoss", "Objective", "Penalty", "ScratchBooster", "Split",
           "SplitFinder", "SquaredError", "TreeGrower"]
