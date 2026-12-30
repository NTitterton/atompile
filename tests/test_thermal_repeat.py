"""The first and second drive passes must use independent saved-state restarts."""

import gzip
import json
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm.workshop import thermal_repeat as t


def test_protocol_and_schedule(tmp_path):
    labels = t.schedule("measure")
    assert len(labels) == len(set(labels)) == 6
    assert labels == t.schedule("repeat")[::-1]
    assert digest(t.RULES) == t.check.PROTOCOL
    assert set(t.identity()) >= {
        "configs/same-temperature.json",
        "scripts/workshop/thermal_repeat.py",
        "atompile/same_temperature.py",
    }
    with pytest.raises(ValueError):
        t.schedule("wrong")
    fake = tmp_path / "alias"
    fake.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="private"):
        t.parts(fake, "measure", t.check.spec("lighter", "quarter"), "zero")


def test_actual_complete_panel():
    if not t.RESULT.exists():
        pytest.skip("Need matched thermal drives")
    cfg, _, cases, observers = t.inputs()
    result = json.loads(t.RESULT.read_bytes())
    assert result["samples"] == digest(t.SAMPLES)
    assert result["script"] == digest(Path("scripts/workshop/thermal_repeat.py"))
    assert result["code"] == t.identity()
    raw = json.loads(gzip.decompress(t.SAMPLES.read_bytes()))
    score = t.check.report(cfg, cases, raw["records"], observers)
    assert all(result[k] == v for k, v in score.items())
    assert result["endpoints"] == raw["endpoints"]
    assert all(
        0 <= r["force_error_eV_A"] <= 2e-6 and 0 <= r["energy_error_eV"] <= 2e-6
        for r in result["endpoints"]
    )
