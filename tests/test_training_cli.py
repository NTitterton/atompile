"""Catch conflicts between the shared and task-specific arguments before loading CUDA."""

import runpy
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "assembly_model",
        "assess_science",
        "force_model",
        "cache_decoder",
        "edit_predictions",
        "revision_model",
        "evaluate_decoder",
        "train_decoder",
    ],
)
def test_training_entry_points(name, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(script), run_name="__main__")
    assert done.value.code == 0
    usage = capsys.readouterr().out
    assert "--config" in usage
    if name in ("assembly_model", "edit_predictions"):
        assert "--assembly-config" in usage
