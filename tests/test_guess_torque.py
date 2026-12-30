"""Keep the practice chart and every signed observation on the original coordinates."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def quiz(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import guess_torque

    return guess_torque


def test_displayed_curves(quiz):
    if not quiz.RAW.exists():
        pytest.skip("Need Rim Signals traces")
    data = quiz.dataset()
    assert len(data["cases"]) == 24
    for case in data["cases"]:
        curves = case["curves"]
        assert set(curves) == {"positive", "zero", "negative"}
        assert curves["negative"]["late"] < curves["zero"]["late"] < curves["positive"]["late"]
        for trace in curves.values():
            assert len(trace["y"]) == 151 and trace["y"][0] == 0.0
            assert trace["late"] == pytest.approx(sum(trace["y"][-40:]) / 40, abs=5.1e-7)
    for method in ("late", "fit"):
        pairs = [
            (r["curves"]["positive"][method] > 0, r["curves"]["negative"][method] < 0)
            for r in data["cases"]
        ]
        assert sum(sum(p) for p in pairs) == 26
        assert sum(all(p) for p in pairs) == 2


def test_rebuild_offline(quiz):
    if not quiz.PAGE.exists():
        pytest.skip("Need rendered exercise")
    html = quiz.PAGE.read_text()
    data = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
    assert data == quiz.dataset()
    assert quiz.build(data) == html.encode()
    for fragment in (
        "<script src",
        "fetch(",
        "XMLHttpRequest",
        "import(",
        "<iframe",
        "localStorage",
        "sessionStorage",
    ):
        assert fragment not in html
    with pytest.raises(ValueError):
        quiz.build({"data": "</script>"})
