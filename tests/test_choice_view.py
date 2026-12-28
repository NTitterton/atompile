"""Check every linked decision, installation and start in the offline selector comparison."""

import json
import re
from pathlib import Path

import pytest

from atompile import guide
from atompile import selector_results as sr
from nanollm.workshop import drive_replay


def test_every_choice_on_every_panel():
    page = Path("examples/assembly/choices.html").read_text()
    raw = re.search(r'<script id="measurements" type="application/json">(.+?)</script>', page)
    assert raw and "__CHOICE_DATA__" not in page
    data = json.loads(raw[1])
    plan = sr.load()
    ref = json.loads(Path("reports/drive-selector.json").read_bytes())
    assert data["choices"] == ref["choices"] == sr.PIN
    assert data["manifest"] == guide.read()["editions"]["two-drives"]["manifest"]
    assert data["machines"] == list(map(json.loads, plan["options"]))
    assert data["logits"] == plan["scores"]
    assert set(data["groups"]) == set(ref["panels"])
    assert len(data["sites"]) == 192 and data["issues"][0] == [] and all(data["issues"][1:])
    for index, site in enumerate(data["sites"]):
        for spec in data["machines"] if index in (0, 191) else data["machines"][:1]:
            design, stress = drive_replay.request(dict(machine=spec, **site))
            assert design.vector == [spec[k] for k in drive_replay.FIELDS]
            assert stress.vector == site["normalized"]
    for stage, item in data["groups"].items():
        expected = ref["panels"][stage]
        assert len(item["values"]) == expected["installations"]
        assert set(item["policies"]) == {*sr.MODELS, "fixed", "oracle"}
        for row in item["values"]:
            assert len(row) == len(data["machines"])
            for trial in row:
                assert len(trial) == 8 and all(j in range(len(data["issues"])) for j in trial)
        for method, group in item["policies"].items():
            if method != "league":
                assert item["deltas"][method] == expected["league_minus"][method]
            assert group["scores"] == expected["selected_scores"][method]
            assert len(group["actions"]) == expected["requests"]
            for i, index in enumerate(group["actions"]):
                if method != "oracle":
                    assert sr.assignment(plan, method, i)["action"] == index
                counts = [row[index].count(0) for row in item["values"][4 * i : 4 * i + 4]]
                assert group["scores"][i] == sum(16 if x == 8 else x for x in counts) / 64


def test_comparison_from_tables_when_available():
    folder = Path("artifacts/tables/two-drives")
    if not (folder / "manifest.json").is_file():
        pytest.skip("Download the public Two Drives tables to rebuild the inspection")
    import importlib.util

    spec = importlib.util.spec_from_file_location("choice_view", "scripts/workshop/choice_view.py")
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    assert ui.PAGE.read_text() == ui.render(ui.payload(folder))
