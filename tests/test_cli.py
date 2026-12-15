"""Config-driven runs and the command-line interface."""

import json
import shutil
from pathlib import Path

import pytest

from whobpyt.cli import main

CONFIGS = Path(__file__).parent.parent / "configs"


def test_info(capsys):
    main(["info", "--model", "jansen_rit"])
    out = json.loads(capsys.readouterr().out)
    assert "jansen_rit" in out["models"]
    assert any(p["name"] == "a" for p in out["model"]["params"])


def test_simulate_then_fit(tmp_path, capsys):
    cfg_dir = tmp_path / "configs"
    shutil.copytree(CONFIGS, cfg_dir)
    main(["simulate", str(cfg_dir / "jr_toy_simulate.yaml"), "--out", str(tmp_path / "runs/jr_sim")])
    sim = json.loads(capsys.readouterr().out)
    assert sim["result"]["outputs"]["eeg"]["shape"] == [2, 4, 300]
    assert (tmp_path / "runs/jr_sim/simulation.npz").exists()

    main(["fit", str(cfg_dir / "jr_toy_fit.yaml"), "--out", str(tmp_path / "runs/jr_fit")])
    fit = json.loads(capsys.readouterr().out)
    assert fit["fit"]["epochs"] == 3
    assert set(fit["fit"]["best_params"]) == {"a", "b"}
    assert (tmp_path / "runs/jr_fit/fitted_params.json").exists()
