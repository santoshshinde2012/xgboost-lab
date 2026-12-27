import hashlib
from pathlib import Path

import numpy as np
import pytest

from poc.data import RemoteFile
from poc.experiments import ALL_EXPERIMENTS
from poc.experiments.gamma import Gamma
from poc.results import ResultStore


def test_results_round_trip(tmp_path):
    store = ResultStore(tmp_path / "results")
    store.save("x", {"a": np.float64(1.5), "b": np.arange(3)})
    assert store.load("x") == {"a": 1.5, "b": [0, 1, 2]}


def test_results_reject_what_json_cannot_hold(tmp_path):
    with pytest.raises(TypeError, match="cannot store"):
        ResultStore(tmp_path).save("x", {"a": object()})


@pytest.mark.parametrize("tampered", [False, True])
def test_download_is_checked(tmp_path, tampered):
    source = tmp_path / "source.txt"
    source.write_text("data")
    digest = hashlib.sha256(b"other" if tampered else b"data").hexdigest()
    remote = RemoteFile("copy.txt", source.as_uri(), digest)
    if tampered:
        with pytest.raises(ValueError, match="checksum"):
            remote.fetch(tmp_path / "cache")
    else:
        assert remote.fetch(tmp_path / "cache").read_text() == "data"


def test_experiment_names_are_unique():
    names = [e.name for e in ALL_EXPERIMENTS]
    assert len(set(names)) == len(names)


def test_exact_and_hist_apply_gamma_at_different_times(fake_data):
    result = Gamma(fake_data, threads=1).run()
    assert result["library_reported_gain"] == 2 * result["textbook_gain_with_half"]
    assert result["xor_gamma_5"]["exact"]["splits_kept"] == 3
    assert result["xor_gamma_5"]["hist"]["splits_kept"] == 0


def test_draw_all_accepts_any_result_reader_and_figure_registry(tmp_path):
    from poc.figures import decision_tree, draw_all

    class InMemoryReader:
        def load(self, name: str):
            raise AssertionError(f"unexpected load: {name}")

    drawn = list(draw_all(InMemoryReader(), tmp_path, figures={"tree": decision_tree}))
    assert drawn == [tmp_path / "tree.png"]
    assert drawn[0].stat().st_size > 0


def test_cli_list_and_run_end_to_end(tmp_path, fake_data, capsys):
    from poc.__main__ import main

    main(["list"])
    listed = capsys.readouterr().out
    assert "parity" in listed and "importance" in listed

    store = ResultStore(tmp_path / "results")
    main(["run", "gamma"], data=fake_data, store=store, figures_dir=tmp_path / "figures",
         threads=1)
    assert (tmp_path / "results" / "00_machine.json").exists()
    assert store.load("02_gamma")["library_reported_gain"] == 112.5


def test_every_registered_chart_is_drawn(tmp_path):
    """Every chart in the FIGURES registry is drawn and saved as a PNG in the given folder."""
    from poc.figures import FIGURES, draw_all

    store = ResultStore(Path(__file__).resolve().parents[1] / "results")
    drawn = list(draw_all(store, tmp_path))
    assert {p.name for p in drawn} == {f"{name}.png" for name in FIGURES}
    assert all(p.stat().st_size > 0 for p in drawn)
    assert len(drawn) == 10
