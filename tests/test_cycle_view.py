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
