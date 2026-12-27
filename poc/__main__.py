"""Command line entry point: python -m poc run | figures | all | list."""

import argparse
import inspect
import logging
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

from .data import DataSource, PublicData
from .environment import THREADS, describe_machine
from .experiments import ALL_EXPERIMENTS, Experiment
from .figures import draw_all
from .results import ResultStore

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"
log = logging.getLogger("poc")


def experiment_registry(
    classes: Sequence[type[Experiment]] = ALL_EXPERIMENTS,
) -> dict[str, type[Experiment]]:
    return {e.name.split("_", 1)[1]: e for e in classes}


def run_experiments(
    names: Sequence[str],
    *,
    registry: Mapping[str, type[Experiment]],
    data: DataSource,
    store: ResultStore,
    threads: int = THREADS,
    root: Path = ROOT,
) -> list[Path]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    store.save("00_machine", describe_machine())
    saved: list[Path] = []
    for name in names or list(registry):
        log.info("running %s", name)
        path = store.save(registry[name].name, registry[name](data, threads).run())
        saved.append(path)
        log.info("saved %s", _display_path(path, root))
    return saved


def render_figures(store: ResultStore, figures_dir: Path, *, root: Path = ROOT) -> list[Path]:
    drawn: list[Path] = []
    for path in draw_all(store, figures_dir):
        drawn.append(path)
        log.info("drew %s", _display_path(path, root))
    return drawn


def _display_path(path: Path, root: Path) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        return path


def main(
    argv: list[str] | None = None,
    *,
    data: DataSource | None = None,
    store: ResultStore | None = None,
    figures_dir: Path | None = None,
    threads: int = THREADS,
) -> None:
    experiments = experiment_registry()
    parser = argparse.ArgumentParser(prog="python -m poc", description=__doc__)
    figures_option = argparse.ArgumentParser(add_help=False)
    figures_option.add_argument(
        "--figures",
        type=Path,
        default=argparse.SUPPRESS,
        metavar="DIR",
        help="folder for the charts (default: figures/ in this project)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd, help_text in (
        ("run", "run experiments and save their results"),
        ("all", "run experiments and redraw all charts end to end"),
    ):
        sub = commands.add_parser(cmd, help=help_text, parents=[figures_option])
        sub.add_argument("names", nargs="*", metavar="experiment",
                         help=f"any of: {', '.join(experiments)}. Default: all")
    commands.add_parser(
        "figures", help="redraw the charts from saved results", parents=[figures_option]
    )
    commands.add_parser("list", help="list the experiments", parents=[figures_option])
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    active_store = store or ResultStore(ROOT / "results")
    active_figures = figures_dir or getattr(args, "figures", None) or FIGURES_DIR

    if args.command == "list":
        for name, experiment in experiments.items():
            summary = inspect.getdoc(inspect.getmodule(experiment)) or ""
            print(f"{name:14} {summary.splitlines()[0]}")
    elif args.command == "figures":
        render_figures(active_store, active_figures)
    else:
        unknown = set(args.names) - set(experiments)
        if unknown:
            parser.error(f"unknown experiment: {', '.join(sorted(unknown))}")
        active_data = data or PublicData(ROOT / "data")
        run_experiments(args.names, registry=experiments, data=active_data,
                        store=active_store, threads=threads)
        if args.command == "all":
            render_figures(active_store, active_figures)


if __name__ == "__main__":
    main()
