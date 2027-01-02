"""Check the trial runner against a historical control and a small temporary archive."""

import gzip
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.workshop import remaining_exchanges as work

    assert "scripts.workshop.refill_loads" in sys.modules
    return work


def test_archive(tmp_path, api):
    dest = tmp_path / "observed.gz"
    rows = {"a": {"ok": True}}
    assert api.archive(dest, rows, True) == rows
    assert api.archive(dest, None, False) == rows
    assert api.archive(dest, rows, True) == rows
    saved = dest.read_bytes()
    with pytest.raises(ValueError):
        api.archive(dest, {"a": {"ok": False}}, True)
    assert saved == dest.read_bytes()
    alias = tmp_path / "alias"
    alias.symlink_to(dest)
    with pytest.raises(ValueError):
        api.archive(alias, rows, False)
    dest.write_bytes(gzip.compress(b'{"a":0,"a":1}'))
    with pytest.raises(ValueError):
        api.archive(dest, None, False)


def test_historical_replay(api):
    x = api.study
    plan, past, obs = x.prepare()
    info = api.identity(plan, past, x.stamp(plan))
    assert info["protocol"] == x.PIN and info["previous"] == plan["previous"]
    with pytest.raises(ValueError):
        api.identity(plan, dict(past, runner="f" * 64), x.stamp(plan))
    for key in x.CONTROLS:
        row = past["results"][key]
        j = plan["jobs"][key]
        y = x.original.details(key, past["drawings"][key], j, row)
        assert y["successes"] == (7 if key == x.CONTROLS[0] else 5)
        assert len(api.trial.static.states(obs[key])) == 17
    with pytest.raises(ValueError):
        api.evaluate(plan, past, obs, {}, dict(obs), x.stamp(plan))


def test_boundaries(api):
    with pytest.raises(SystemExit):
        api.main(["measure", "--previous", "f" * 64])
    with pytest.raises(SystemExit):
        api.main(["plan", "--previous", "0" * 64, "--plan", "1" * 64])
