"""Charts of this proof of concept, drawn from results/*.json. No measured number is typed here."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure

from .booster import Penalty, ScratchBooster, SquaredError
from .experiments.gamma import HOUSE_AREAS, HOUSE_PRICES
from .results import ResultReader

FigureBuilder = Callable[[ResultReader], Figure]

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, AXIS, QUIET = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9bec5"
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Inter", "Arial", "DejaVu Sans") if f in INSTALLED],
    "font.size": 11, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def draw_all(results: ResultReader, folder: Path,
             figures: Mapping[str, FigureBuilder] | None = None) -> Iterator[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in (FIGURES if figures is None else figures).items():
        figure = draw(results)
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=170, facecolor="white")
        plt.close(figure)
        yield path


def _titled(fig: Figure, title: str, note: str) -> Figure:
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.text(0.015, 0.975, title, fontsize=14, weight="bold", va="top")
    fig.text(0.015, 0.905, note, fontsize=10.5, color=MUTED, va="top")
    return fig


def decision_tree(results: ResultReader) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.set_axis_off()
    ax.set(xlim=(0, 10), ylim=(0, 6))
    boxes = {(5, 4.9): ("Is the floor area below 85 m²?", "#eaf2fc", BLUE),
             (2.4, 1.2): ("Predict 11\n(average of 10, 12 and 11)", "#f4f6f8", QUIET),
             (7.6, 1.2): ("Predict 21\n(average of 20, 22 and 21)", "#f4f6f8", QUIET)}
    for x, answer in ((2.4, "Yes"), (7.6, "No")):
        ax.plot([5, x], [4.9, 1.2], color=AXIS, lw=2, zorder=1)
        ax.text((5 + x) / 2, 3.05, answer, ha="center", va="center", weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 4})
    for (x, y), (text, fill, edge) in boxes.items():
        ax.text(x, y, text, ha="center", va="center", fontsize=12, zorder=3, linespacing=1.5,
                bbox={"boxstyle": "round,pad=0.7", "facecolor": fill, "edgecolor": edge, "lw": 1.5})
    return _titled(fig, "A decision tree is a set of yes-or-no questions",
           "One question, called a split, and two end points, called leaves")


def boosting_rounds(results: ResultReader) -> Figure:
    area = HOUSE_AREAS[:, 0]
    start = float(HOUSE_PRICES.mean())
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), sharey=True)
    for trees, ax in enumerate(axes):
        booster = ScratchBooster.exact(SquaredError(), n_rounds=trees, eta=1.0, max_depth=1,
                                       base_margin=start).fit(HOUSE_AREAS, HOUSE_PRICES)
        guess = booster.predict_margin(HOUSE_AREAS)
        ax.vlines(area, guess, HOUSE_PRICES, color=QUIET, lw=1.5, zorder=1)
        ax.plot(area, guess, "_", ms=17, mew=4, color=BLUE, label="Prediction")
        ax.plot(area, HOUSE_PRICES, "o", ms=8, color=INK, mec="white", mew=1.5,
                label="Real price")
        ax.set_title(("First guess: the average", "After tree 1", "After tree 2")[trees],
                     fontsize=11, loc="left", color=INK)
        ax.set(xlabel="Floor area (m²)", xlim=(42, 128), ylim=(8, 24))
    axes[0].set_ylabel("Price")
    axes[0].legend(loc="upper left")
    return _titled(fig, "Each tree closes part of the remaining gap",
           "Six houses. The gray lines show what is still missing")


def split_gain(results: ResultReader) -> Figure:
    x, g = HOUSE_AREAS[:, 0], HOUSE_PRICES.mean() - HOUSE_PRICES
    penalty = Penalty()

    def score(part: np.ndarray) -> float:
        return float(penalty.score(part.sum(), len(part)))

    gains = [score(g[:k]) + score(g[k:]) - score(g) for k in range(1, 6)]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    names = [f"{(x[k-1] + x[k]) / 2:g}" for k in range(1, 6)]
    colors = [BLUE if v == max(gains) else QUIET for v in gains]
    bars = ax.bar(names, gains, width=0.5, color=colors)
    ax.bar_label(bars, [f"{v:.1f}" for v in gains], padding=3, color=INK)
    ax.set(xlabel="Where to cut (floor area, m²)", ylabel="Gain")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 130)
    return _titled(fig, "The best cut is where the price jumps",
           "Gain for each of the five possible cuts between six houses, with lambda = 1")


def shrinkage(results: ResultReader) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    curves = results.load("04_shrinkage")["seed0_validation_curves"]
    for (eta, v), c in zip(curves.items(), (YELLOW, AQUA, ORANGE, BLUE), strict=True):
        v = np.array(v)
        best = v.argmin() + 1
        ax.plot(np.arange(1, len(v) + 1), v, color=c,
                label=f"Learning rate {float(eta):g} (best at tree {best:,})")
        ax.plot(best, v.min(), "o", ms=8, color=c, mec="white", mew=2, zorder=5)
    ax.set_xscale("log")
    ax.set_ylim(0.42, 0.9)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9], ["$50k", "$60k", "$70k", "$80k", "$90k"])
    ax.set(xlabel="Number of trees", ylabel="Typical miss (RMSE)")
    ax.legend()
    return _titled(fig, "Smaller steps get closer, but need more trees",
           "California house values, validation data. Dots mark the lowest point of each line")


def curvature(results: ResultReader) -> Figure:
    d = results.load("03_curvature")["adult_seed0_validation_curves"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, lab, c in (("newton", "True curvature, h = p(1 − p)", BLUE),
                      ("first_order", "Constant curvature, h = 0.25", ORANGE)):
        v = np.array(d[k])
        ax.plot(np.arange(1, len(v) + 1), v, color=c, label=lab)
        ax.plot(v.argmin() + 1, v.min(), "o", ms=8, color=c, mec="white", mew=2, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.legend()
    ax.set(xlabel="Trees (log scale)", ylabel="Validation log loss")
    return _titled(fig, "With true curvature, the model gets there in far fewer trees",
           "Adult income, first of five data splits. Dots mark each run's lowest validation loss")


def speed(results: ResultReader) -> Figure:
    d = pd.DataFrame(results.load("07_speed")["times"])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m, c in (("exact", YELLOW), ("approx", ORANGE), ("hist", BLUE)):
        s = d[d.method == m]
        ax.plot(s.rows, s.median_s, "o-", ms=8, mec="white", mew=2, color=c, label=m)
        ax.annotate(f"{m}  {s.median_s.iloc[-1]:.1f} s", (s.rows.iloc[-1], s.median_s.iloc[-1]),
                    xytext=(9, 0), textcoords="offset points", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8500, 640000)
    ax.set_xticks([1e4, 3e4, 1e5, 284807], ["10k", "30k", "100k", "285k"])
    ax.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    ax.legend()
    ax.set(xlabel="Training rows, 30 features (log scale)", ylabel="Seconds (log scale)")
    machine = results.load("00_machine")
    note = (f"50 trees of depth 6, {machine['threads_used']} CPU threads "
            f"({machine['cpu']}), median of 3 runs")
    return _titled(fig, "Binning the data is what makes training fast", note)


def benchmark(results: ResultReader) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True)
    models = ["Linear model", "Random forest", "sklearn HistGB", "LightGBM", "CatBoost", "XGBoost"]
    order = [f"{m}, {how}" for how in ("defaults", "tuned") for m in models]
    for ax, name, title in zip(axes, ("california", "adult"),
                               ("House values: typical miss, $100,000s",
                                "Income: error in the probabilities"),
                               strict=True):
        d = pd.DataFrame(results.load("08_benchmark")[name]["runs"])
        d["model"] += ", " + d["setup"]
        for i, m in enumerate(order[::-1]):
            s = d[d.model == m].score
            c = BLUE if "XGBoost" in m else QUIET
            ax.plot(s, [i] * len(s), "o", ms=5, color=c, alpha=.45, mew=0)
            ax.plot(s.mean(), i, "o", ms=10, color=c, mec="white", mew=2, zorder=5)
            ax.annotate(f"{s.mean():.3f}", (s.max(), i), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=10)
        ax.set_yticks(range(len(order)), order[::-1])
        ax.margins(x=0.16)
        ax.set_title(title, fontsize=11, loc="left", color=MUTED)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", colors=INK)
    return _titled(fig, "Once tuned, the four boosting libraries are nearly level",
           "Large dot: mean over five random splits. Small dots: single splits. Lower is better")


def importance(results: ResultReader) -> Figure:
    d = pd.DataFrame(results.load("10_importance")["features"]).set_index("feature")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, k, t in ((axes[0], "weight", "Times used in a split"),
                     (axes[1], "permutation", "Extra error when shuffled")):
        s = d[k].sort_values()
        colors = [ORANGE if f == "pure_noise" else BLUE for f in s.index]
        ax.barh(s.index, s, height=.6, color=colors)
        ax.set_title(t, fontsize=11, loc="left", color=MUTED)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", colors=INK)
        ax.annotate(f"{s['pure_noise']:,.0f}" if k == "weight" else f"{s['pure_noise']:.4f}",
                    (s["pure_noise"], s.index.get_loc("pure_noise")), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=10)
    rank = int(d.weight.rank(ascending=False)["pure_noise"])
    return _titled(fig, f"Split counts rank a column of random numbers #{rank} of {len(d)}",
           "Adult income with one added column of pure noise (orange). Same model in both panels")


def extrapolation(results: ResultReader) -> Figure:
    d = {k: np.array(v) for k, v in results.load("06_extrapolation").items()}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(0, 10, color="#f4f6f8", lw=0)
    ax.grid(False)
    ax.plot(d["x"], d["linear"], color=ORANGE, label="Linear regression")
    ax.plot(d["x"], d["xgboost"], color=BLUE, label="XGBoost")
    ax.text(0.3, 41, "Range seen in training", color=MUTED)
    ax.set_xlim(0, 15)
    ax.set_ylim(-2, 47)
    ax.set(xlabel="x", ylabel="Prediction")
    ax.legend(loc="lower right")
    return _titled(fig, "Outside the training range, a tree model goes flat",
           "Simulated data: y = 3x plus noise, trained only on x between 0 and 10")


def imbalance(results: ResultReader) -> Figure:
    r = results.load("09_imbalance")
    table = pd.DataFrame(r["runs"])
    variants = (("plain", "Normal", BLUE),
                ("weighted", f"scale_pos_weight\n= {r['scale_pos_weight']:.0f}", ORANGE),
                ("delta_step", "max_delta_step\n= 1", AQUA))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    x = np.arange(len(variants))
    for ax, key, title, fmt in (
            (axes[0], "expected_frauds", "Frauds the model expects", "{:,.0f}"),
            (axes[1], "average_precision", "Average precision (quality of the ranking)", "{:.3f}")):
        for i, (variant, _label, color) in enumerate(variants):
            values = table[table.variant == variant][key]
            ax.bar(i, values.mean(), width=0.6, color=color)
            ax.plot(np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values)), values,
                    "o", ms=5, color=INK, alpha=.45, mew=0, zorder=4)
            top = max(values.max(), values.mean())
            ax.annotate(fmt.format(values.mean()), (i, top), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=10, color=INK)
        ax.set_xticks(x, [label for _, label, _ in variants])
        ax.tick_params(axis="x", colors=INK)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=11, loc="left", color=MUTED)
        ax.margins(y=0.18)
    real = r["test_frauds"]
    axes[0].axhline(real, color=MUTED, ls="--", lw=1.2, zorder=1)
    axes[0].text(len(variants) - 0.55, real * 1.7, f"{real} real frauds", ha="right",
                 va="bottom", fontsize=10, color=MUTED)
    axes[0].set_yscale("log")
    axes[0].set_ylim(30, 6000)
    axes[0].set_yticks([50, 100, 300, 1000, 3000], ["50", "100", "300", "1,000", "3,000"])
    axes[0].minorticks_off()
    axes[0].set_ylabel("Count (log scale)")
    return _titled(fig, "Reweighting barely changes the ranking, but inflates the fraud count",
                   "Credit card fraud, five runs. Bars: averages. Dots: single runs")


FIGURES: dict[str, FigureBuilder] = {
    "decision_tree": decision_tree, "boosting_rounds": boosting_rounds, "split_gain": split_gain,
    "learning_rate": shrinkage, "curvature": curvature, "speed": speed, "comparison": benchmark,
    "importance": importance, "extrapolation": extrapolation,
    "imbalance": imbalance}

