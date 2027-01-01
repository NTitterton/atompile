"""Verify the First Miss drawing geometry and keep the blind version free of labels."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import miss_desk as desk


def payload(html):
    return json.loads(
        html.split(b'<script type="application/json" id="source">', 1)[1].split(b"</script>")[0]
    )


def test_blind_is_reproducible(monkeypatch):
    def prohibited(*args):
        pytest.fail("Unexpected force report")

    monkeypatch.setattr(desk, "results", prohibited)
    monkeypatch.setattr(desk.game, "truth", prohibited)
    read = desk.game.read

    def historical(name):
        if name not in ("sign-examples", "miss-orders"):
            prohibited()
        return read(name)

    monkeypatch.setattr(desk.game, "read", historical)
    html, note = desk.build()
    assert desk.PAGE.read_bytes() == html
    assert desk.REPORT.read_bytes() == desk.policy.p.encode(note)
    assert note["grade"] is None and note["players"] == 35
    assert note["drawings"] == 196 and note["atoms"] == 1979304
    assert note["bytes"] == len(html) < 1_000_000
    data = payload(html)
    assert set(data) == {"cases", "orders", "signs", "different", "rotor", "notice"}
    assert data["different"] == [1, 51, 195]
    assert all(set(x) == {"id", "name", "group", "mass", "estimate", "prob"} for x in data["cases"])
    assert data["notice"] == desk.NOTICE.read_text()
    assert all(desk.game.decode(desk.game.replay(t)) == t for t in data["orders"].values())
    assert b"default-src 'none'" in html and b"fetch(" not in html


def test_distinct_local_geometries():
    data = payload(desk.PAGE.read_bytes())
    rotor = data["rotor"]
    parent = np.asarray(rotor["parent"])
    assert len(parent) == 10127
    counts = Counter(parent[:, 4])
    assert [counts[k] for k in range(9)] == [219, 190, 228, 228, 250, 223, 229, 227, 1587]
    assert np.all(parent[parent[:, 4] != 9, 3] == 6)
    assert len({x["hash"] for x in rotor["parts"]}) == 196
    for item in rotor["parts"]:
        assert set(item) == {"drop", "extra", "atoms", "hash"}
        assert len(item["drop"]) == len(set(item["drop"]))
        assert not any(parent[i, 4] != 9 for i in item["drop"])
        assert all(a[3:] == [1, 9] for a in item["extra"])
        assert len(parent) - len(item["drop"]) + len(item["extra"]) == item["atoms"]


def test_wrong_pin_and_missing_label():
    with pytest.raises(ValueError):
        desk.results([], {}, "x" * 64)
    with pytest.raises(ValueError):
        desk.results([], {}, None)
    with pytest.raises(ValueError):
        desk.game.decode(desk.game.replay([list(range(8)) for _ in range(196)])[:-10])


def test_rounded_sites_do_not_move_a_load():
    # Coordinates that round to identical radii can have different roles.
    from types import SimpleNamespace

    angles = np.arange(8) * np.pi / 4 + 0.1
    rim = np.column_stack([42 * np.cos(angles), 42 * np.sin(angles), np.zeros(8)])
    v = np.vstack((rim, [0, 0, 0], [39.9999, 0, 0], [40.0001, 0, 0]))
    z = np.full(len(v), 6)
    rows = desk.points(SimpleNamespace(xyz=v, numbers=z))
    assert list(rows[:8, 4]) == list(range(8))
    assert list(rows[8:, 4]) == [8, 9, 0]
    assert np.array_equal(rows[-1, :4], rows[-2, :4])


@pytest.mark.skipif(
    not Path("reports/miss-desk-measured.json").exists(), reason="Waiting for First Miss grades"
)
def test_scored():
    path = Path("reports/miss-desk-measured.json")
    pin = desk.game.PINS["first-miss"]
    html, note = desk.build(pin)
    assert path.read_bytes() == desk.policy.p.encode(note)
    assert Path("examples/benchmark/first-miss-measured.html").read_bytes() == html
    data = payload(html)
    answers = data.pop("answers")
    assert data == payload(desk.PAGE.read_bytes())
    assert answers["reasons"] == desk.game.truth(desk.game.inputs()[1])
    assert sum(map(len, answers["readings"])) == 1568
