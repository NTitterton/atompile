"""Review all six deletion sequences before testing any lighter gear."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def search(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import lighter_gears

    return lighter_gears


def test_history_and_nominations(search):
    p = Path("reports/lighter-gears.json")
    assert search.digest(p) == "64a8edc477fca5fd7cd0343e05bb72962a725efbddf2c15c57dd4229ac6776af"
    data = json.loads(p.read_bytes())
    history = json.loads(search.read(Path("reports/lighter-paths.json.gz")))
    search.verify(data, history)
    assert sum(len(v) for block in history.values() for v in block.values()) == 3072
    assert len(data["nominations"]) == 12
    for arm in search.m.settings()["guide"]:
        unique = set()
        for item in data["selection"].values():
            summary = item[arm]
            for floor, q in summary["choices"].items():
                unique.add(q["carbon_sha256"])
                assert int(floor) <= 100 * q["predicted"] <= 85
                assert q["pair_mDa"] < summary["start_mDa"]
                assert q["proposal"] == q["path"][-1]
        assert len(unique) == 6
    del data["nominations"][next(iter(data["nominations"]))]
    assert data["nominations"] != search.nominees(data["selection"])
    history["240317"]["once"][0]["id"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        search.verify(data, history)
