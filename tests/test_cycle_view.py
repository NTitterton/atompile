"""The browser view must report each grade and signed work of the saved training game."""

import importlib
import json
from pathlib import Path

import pytest

from nanollm.gears.cycle_exam import example


def test_all_practice_measurements_and_work(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    view = importlib.import_module("cycle_view")
    source = example()
    trial = source["episode"]
    motions = {r["token"]: r for r in source["motions"]}
    q = view.compact(trial, motions)
    assert q["chosen"] is None
    assert q["id"] == trial["id"]
    assert q["options"][1]["reward"] == pytest.approx(-0.081799609)
    for p, option in zip(trial["proposals"], q["options"], strict=True):
        assert p["code"] == option["code"]
        for r, a in zip(p["trials"], option["readings"], strict=True):
            token = r["token"]
            assert a[0] == r["failed"]
            assert a[-1] == token
            raw = motions[token]
            for name, actual in zip(view.VALUES, a[1:-1], strict=True):
                assert actual == pytest.approx(raw[name], rel=0, abs=5.01e-10)
    page = view.render([q])
    assert page == Path("examples/drive/practice.html").read_text()
    assert view.MARK not in page
    altered = dict(q, prompt="</script><script>alert(1)</script>")
    safe = view.render([altered])
    assert altered["prompt"] not in safe
    assert json.loads(safe.split('type="application/json">')[1].split("</script>")[0])["rows"] == [
        altered
    ]
    with pytest.raises(ValueError, match="outside"):
        view.compact(trial, motions, "999")


def test_full_panel_scores_and_released_policy(monkeypatch):
    from nanollm.gears import cycle_models

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    view = importlib.import_module("cycle_view")
    rows = view.test_panel(Path("reports"))
    assert view.render([view.practice(), *rows]) == Path("examples/drive/cycles.html").read_text()
    assert len(rows) == 96
    assert {r["id"]: r["chosen"] for r in rows} == cycle_models.submit("joint")
    chosen = [next(o for o in r["options"] if o["code"] == r["chosen"]) for r in rows]
    assert sum(len(o["readings"]) for r in rows for o in r["options"]) == 1920
    report = json.loads(Path("reports/league-evaluation.json").read_bytes())
    expected = report["results"]["summary"]["joint.duel"]["overall"]
    assert sum(o["score"] for o in chosen) / len(rows) == pytest.approx(
        expected["delivery"], abs=5.01e-11
    )
    assert sum(not trial[0] for o in chosen for trial in o["readings"]) == expected["passed"]
    assert (
        sum(all(not trial[0] for trial in o["readings"]) for o in chosen) == expected["all_passed"]
    )
