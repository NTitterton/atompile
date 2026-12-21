"""The standalone source explorer must match the checked audit and table inventories."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def guide(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("breakdown")


def test_live_data_in_offline_guide(guide):
    source = guide.HTML.read_text(encoding="utf8")
    data = guide.payload(Path("reports"))
    assert guide.render(data, source) == source
    assert len(source.encode()) < 1_000_000
    assert "script src=" not in source and "fetch(" not in source
    assert len(data["sources"]) == 61 and len(data["sets"]) == 5
    frames = data["frames"]
    assert sum(r[5] for r in frames) == 36_028_913
    assert sum(r[5] for r in frames if r[1] == "train" and "F" in r[4]) == 24_771_736
    assert sum(r[6] for r in frames if "F" in r[4]) == 982_292_038
    assert sum(r[-1] for r in frames) == 498_857
    assert sum(r[5] for r in frames if r[2] in ("C", "CH") and "F" in r[4]) == 2_073_047
    assert all(r[-2] or "S" not in r[4] for r in frames)
    scores = data["scores"]
    assert scores["total"] == [2502, 800, 684, 1346, 1339]
    assert scores["compositions"] == 1734 and scores["sources"] == 35 and scores["corrected"] == 3
    assert scores["tasks"]["phonon"]["distinct"] == 1
    assert scores["tasks"]["force"]["total"] == [500, 85, 84, 87, 90]
    assert scores["tasks"]["population"]["items"] == {"omol25": [300, 150, 77, 287, 288]}
    assert sum(len(r["items"]) for r in scores["tasks"].values()) == 135
    assert (
        sum(len(t["splits"]) for ds in data["sets"].values() for t in ds["configs"].values()) == 231
    )
    assert len({x["family"] for x in data["sources"].values()}) == 11
    assert sum(r["verified_bytes"] for r in data["sources"].values()) == 2268438651571
    assert sum(r["aligned"] for r in data["sources"].values()) == 2955770
    assert sum(r["fit_questions"] for r in data["sources"].values()) == 57681
    assert data["placement"]["test"]["drive"]["H16-S16"]["robust_possible"] == 241
    assert data["sources"]["moore"]["frames"] == 0
    assert sum(r["requests"] for r in data["assembly"].values()) == 7848


def test_guard_changed_inputs_and_markup(guide):
    folder = Path("reports")

    def read(k):
        return json.loads((folder / (k + ".json")).read_bytes())

    raw = read("atompile")
    raw["sources"]["mp-phonons"]["verified_bytes"] += 1
    with pytest.raises(ValueError, match="audit"):
        guide.sources(folder, read("science-sources"), raw, read("question-replay"))
    storage = read("storage")
    storage["datasets"]["carbon"]["column_page_bytes"]["carbon_forces"]["positions_angstrom"] += 1
    with pytest.raises(ValueError, match="field bytes"):
        guide.inventory(folder, storage, read("snapshots"))
    target = guide.DATA + "{}</script>"
    text = guide.render({"x": "</script><script>"}, target)
    assert text.count("</script>") == 1 and r"\u003c" in text
    with pytest.raises(ValueError, match="duplicate"):
        guide.render({}, target * 2)
