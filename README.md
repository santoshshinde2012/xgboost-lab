# XGBoost Lab

**XGBoost from first principles: the exact split-gain algorithm in NumPy, plus reproducible benchmarks on public tabular datasets.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-blue.svg)](https://mypy-lang.org/)

## Overview

This repository rebuilds the core of XGBoost in readable NumPy: the regularized split gain, the optimal leaf weight, learned default directions for missing values, and the boosting loop. It then checks that small implementation against the XGBoost library and measures the ideas that make gradient boosting work in practice: second-order (Newton) updates, shrinkage, histogram splits, extrapolation limits, class imbalance and feature importance.

Running these checks locally matters because boosting libraries hide these choices behind defaults. Every experiment here saves its measured output to `results/*.json`, so each number in this README can be traced back to a file in the repository and reproduced on your own machine.

## Key Measured Results

Measured on an Apple M5 Max (18 cores, 36 GB RAM) using 4 CPU threads, Python 3.12.13 and XGBoost 3.5.0 (see `results/00_machine.json`). Scores are means over the seeds stored in each result file.

| Experiment | What was measured | Result |
|---|---|---|
| Parity (`01_parity.json`) | From-scratch booster vs. XGBoost on 4,000 held-out rows, 5 cases (squared error, log loss, missing values, gamma) | Largest absolute prediction gap 1.88e-06 |
| Gamma (`02_gamma.json`) | Textbook split gain (with the 1/2 factor) vs. gain reported by XGBoost | 56.25 vs. 112.5; largest gamma that keeps the split is 112.5 for both `exact` and `hist` |
| Curvature (`03_curvature.json`) | Newton vs. first-order boosting, Adult, test log loss | 0.2753 with 358.6 trees vs. 0.2754 with 1,020.4 trees |
| Shrinkage (`04_shrinkage.json`) | Learning rate vs. rounds and test RMSE | eta 1.0: 14.2 rounds, RMSE 0.5828; eta 0.1: 545.8 rounds, RMSE 0.4675; eta 0.03: 1,581.2 rounds, RMSE 0.4659 |
| Missing values (`05_missing.json`) | Native default directions vs. median imputation, about 30% missing | California RMSE, random missingness: 0.4734 native vs. 0.4718 median; Adult log loss, informative missingness: 0.2755 native vs. 0.2763 median |
| Extrapolation (`06_extrapolation.json`) | y = 3x trained on x in [0, 10], evaluated at x = 15 | Truth 45.0, linear regression 44.98, XGBoost 30.25 |
| Speed (`07_speed.json`) | Median training time on 284,807 rows | `exact` 5.312 s, `approx` 1.707 s, `hist` 0.308 s |
| Histogram size (`07_speed.json`) | Test RMSE by `max_bin` | 4 bins 0.7400; 64 bins 0.4720; 256 bins 0.4638; `exact` 0.4659 |
| Benchmark (`08_benchmark.json`) | Six model families, defaults vs. equal tuning budget | California RMSE, tuned: XGBoost 0.4469, LightGBM 0.4448, CatBoost 0.4462, HistGB 0.4466, random forest 0.4839, linear 0.6977 |
| Benchmark (`08_benchmark.json`) | Adult, test log loss | Defaults: CatBoost 0.2723, LightGBM 0.2739, XGBoost 0.2745; tuned: XGBoost 0.2732, CatBoost 0.2730 |
| Imbalance (`09_imbalance.json`) | Credit-card fraud, 75 frauds in 56,962 future test rows | Average precision: plain 0.7877, weighted 0.7905, `max_delta_step` 0.7976; weighted minus plain 95% CI [-0.0240, 0.0160] |
| Importance (`10_importance.json`) | A column of pure noise added to Adult | Split count (`weight`) 1,200, second highest of 15 columns; permutation importance 0.0008 |

## Measured Result Snapshots

All charts below were drawn by `python -m poc figures` from the saved measurements in `results/*.json`.

### A decision tree is a set of yes-or-no questions

![Decision tree with one split on floor area and two leaves](figures/decision_tree.png)

*One split on floor area (below 85 m²) sends the six houses to two leaves, which predict 11 and 21.*

### Each tree closes part of the remaining gap

![Boosting rounds on six houses](figures/boosting_rounds.png)

*Starting from the average price, tree 1 and tree 2 each move the predictions closer to the real prices of the six houses.*

### Split gain

![Split gain for each possible cut between six houses](figures/split_gain.png)

*Of the five possible cuts, the cut at 85 m² has the highest gain, 112.5, which matches the gain reported by the XGBoost library in `results/02_gamma.json`.*

### Learning rate and number of trees

![Validation RMSE against number of trees for four learning rates](figures/learning_rate.png)

*Smaller learning rates need more trees: the best validation point is at tree 12 for learning rate 1, and at tree 1,790 for learning rate 0.03 (seed 0).*

### Second-order curvature

![Validation log loss for true and constant curvature](figures/curvature.png)

*On Adult, boosting with the true curvature reaches its lowest validation loss in far fewer trees than boosting with constant curvature; averaged over five seeds, test log loss is 0.2753 with 358.6 trees against 0.2754 with 1,020.4 trees.*

### Training speed by tree method

![Training seconds for exact, approx and hist tree methods](figures/speed.png)

*On 284,807 rows, `hist` trains in a median 0.308 s, against 1.707 s for `approx` and 5.312 s for `exact`.*

### Six model families compared

![Benchmark of six model families on California housing and Adult income](figures/comparison.png)

*Once tuned, the four boosting libraries are nearly level: tuned California RMSE is 0.4448 to 0.4469 for LightGBM, CatBoost, HistGB and XGBoost.*

### Feature importance and a noise column

![Split counts and permutation importance with a pure noise column](figures/importance.png)

*Split counts rank the pure-noise column #3 of 15, while permutation importance gives it only 0.0008.*

### Extrapolation beyond the training range

![XGBoost and linear regression predictions beyond the training range](figures/extrapolation.png)

*Trained on x between 0 and 10, XGBoost goes flat outside that range: at x = 15 it predicts 30.25, while the truth is 45.0.*

### Class imbalance

![Expected fraud count and average precision for three imbalance settings](figures/imbalance.png)

*`scale_pos_weight` raises the expected fraud count to 1,572 against 75 real frauds, while average precision barely changes (0.788 to 0.790).*

## Architecture and SOLID Design

| Module | Responsibility |
|---|---|
| `poc/booster/objectives.py` | `Objective` protocol with `SquaredError` and `LogLoss` (gradients and Hessians) |
| `poc/booster/penalty.py` | Regularization terms: split gain and optimal leaf weight |
| `poc/booster/splitting.py` | `SplitFinder` protocol, feature matrix handling and best-split search |
| `poc/booster/tree.py` | Builds a regression tree from successive splits |
| `poc/booster/boosting.py` | `ScratchBooster`: the additive boosting loop |
| `poc/models/` | `TabularModel` interface and one adapter per library (XGBoost, LightGBM, CatBoost, HistGB, linear, random forest), plus `Task` for regression and classification |
| `poc/experiments/` | `Experiment` base class and one class per experiment; each returns plain data |
| `poc/data.py` | `DataSource` protocol and `PublicData`, which downloads public datasets and checks SHA-256 |
| `poc/results.py` | `ResultReader` / `ResultWriter` protocols and the JSON `ResultStore` |
| `poc/metrics.py` | RMSE and log loss |
| `poc/environment.py` | Records the machine and library versions |
| `poc/figures.py` | Draws charts from saved results only |
| `poc/__main__.py` | Command line that wires the registries, store and figures together |

How the SOLID principles show up:

- **Single responsibility.** Computing, storing and plotting live in separate modules; experiments never write files or draw charts.
- **Open/closed.** A new objective, model adapter or experiment is a new class registered in `poc/models/__init__.py` or `poc/experiments/__init__.py`.
- **Liskov substitution.** Every model adapter honours the same `TabularModel` interface, and the tests exercise them through it.
- **Interface segregation.** `Objective`, `SplitFinder`, `DataSource` and `ResultReader` are small protocols with one job each.
- **Dependency inversion.** The boosting loop receives its objective and split finder, and experiments receive a `DataSource`, so tests can run on small in-memory data.

## Quickstart

```bash
git clone https://github.com/santoshshinde2012/xgboost-lab.git
cd xgboost-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python 3.12 or newer. On macOS, LightGBM needs OpenMP, which pip does not install: `brew install libomp`.

```bash
python examples/first_model.py     # train a first XGBoost model
python examples/by_hand.py         # watch boosting on six houses

python -m poc list                 # list the ten experiments
python -m poc run gamma            # run one experiment and save its results
python -m poc run                  # run every experiment
python -m poc figures              # redraw charts from saved results into figures/
python -m poc all                  # run every experiment and redraw every chart
```

`python -m poc run` and `python -m poc figures` accept `--figures DIR` to write charts to another folder. Experiments download the public datasets into `data/` on first use (the credit-card fraud file is about 150 MB).

## Experiments

| Name | Question |
|---|---|
| `parity` | Do our predictions match XGBoost's exact method on rows neither has seen? |
| `gamma` | Where exactly does gamma remove a split, and does the tree method matter? |
| `curvature` | Same loss, same trees, but one run is denied the second derivative. |
| `shrinkage` | Learning rate against number of trees, chosen on validation, scored on test. |
| `missing` | Learned default directions against imputation, for two reasons a value goes missing. |
| `extrapolation` | What does a tree model predict beyond the range it was trained on? |
| `speed` | Training time by tree method, then accuracy against histogram size. |
| `benchmark` | Six kinds of model, with defaults and with an equal tuning budget. |
| `imbalance` | Fraud at 1 in 578. Train on the past, test on the future. |
| `importance` | Add a column of pure noise and see which importance measure notices. |

## Project Structure

```
xgboost-lab/
├── examples/
│   ├── by_hand.py
│   └── first_model.py
├── poc/
│   ├── booster/          # objectives, penalty, splitting, tree, boosting
│   ├── experiments/      # one class per experiment
│   ├── models/           # model adapters and tasks
│   ├── data.py
│   ├── environment.py
│   ├── figures.py
│   ├── metrics.py
│   ├── results.py
│   └── __main__.py       # python -m poc
├── figures/              # measured result charts (PNG)
├── results/              # measured outputs (JSON)
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Quality and Testing

```bash
ruff check .     # lint
mypy             # type check poc/ and examples/ (targets set in pyproject.toml)
pytest           # unit and integration tests
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Santosh Shinde.
