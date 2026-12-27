"""The offline game must match the public training split, including losses and ties."""

import json
import re
from pathlib import Path

import pytest

from nanollm.rival import program


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import choices

    return choices


def test_selected_word_probability(viewer):
    code = "005000059005003015"
    probabilities = [[0.0] * 61 for _ in range(6)]
    for row, j in zip(probabilities, program.Edit.parse(code).values, strict=True):
        row[j] = 1
    assert viewer.fields(code, probabilities) == [1.0] * 6
    probabilities[2][59] = 0.5
    with pytest.raises(ValueError):
        viewer.fields(code, probabilities)
    probabilities[2][12] = 0.5
    with pytest.raises(ValueError):
        viewer.fields(code, probabilities)
    probabilities[2][12] = 0
    probabilities[2][0] = 0.5
    assert viewer.fields(code, probabilities)[2] == 0.5
    probabilities[2][59] = 0.0
    probabilities[2][0] = 1.0
    with pytest.raises(ValueError):
        viewer.fields(code, probabilities)


def test_no_inline_payload_execution(viewer):
    data = {"danger": "</script><script>alert('hidden')</script>"}
    html = viewer.render(data).decode()
    assert data["danger"] not in html
    assert json.loads(re.search('id="raw">(.*?)</script>', html)[1]) == data
    assert 'src="http' not in html and "fetch(" not in html


def test_released_decisions(viewer):
    bits = viewer.OUT.read_bytes()
    data = json.loads(re.search('id="raw">(.*?)</script>', bits.decode())[1])
    assert data["manifest"] == viewer.SHA and viewer.render(data) == bits
    assert len(data["items"]) == 288
    previous = {}
    for i, trial in enumerate(data["items"]):
        t, k = divmod(i, 12)
        assert trial["id"] == f"league.{t:03}.{k:02}"
        entries = trial["options"]
        assert len(entries) == 5
        if t:
            assert entries[0]["build"] == previous[k]
        previous[k] = entries[trial["kept"]]["build"]
        for j, r in enumerate(entries):
            assert len(r["tests"]) == 4
            assert all(test[1] == 0 for test in r["tests"] if test[0])
            assert (r["code"] is None) == (j == 0)
            if j:
                assert len(r["prob"]) == 6 and all(0 < x <= 1 for x in r["prob"])
    assert data["items"][0]["kept"] == 4
    successful = data["items"][0]["options"][4]
    assert successful["code"] == "005000059005003015"
    assert all(test[0] == 0 for test in successful["tests"])
    loss = data["items"][23 * 12 + 7]
    selected = loss["options"][loss["kept"]]
    original = loss["options"][0]
    assert selected["score"] < original["score"] and selected["reward"] > original["reward"]


def test_rebuild_from_tables(viewer):
    folder = Path("artifacts/experiments/repairs")
    if not (folder / "manifest.json").exists():
        pytest.skip("Optional public training tables")
    assert viewer.render(viewer.data(folder)) == viewer.OUT.read_bytes()
