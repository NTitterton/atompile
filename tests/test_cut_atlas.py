"""Keep the spring exercise separate from the same 196 wheels with measured outcomes."""

import json
import re

import numpy as np
import pytest

from scripts.workshop import cut_atlas as atlas


def payload(html):
    return (
        html.split(b'<script type="application/json" id="source">', 1)[1]
        .split(b"</script>", 1)[0]
        .strip()
    )


def test_practice_has_no_force_inputs(monkeypatch):
    def forbidden(*args):
        pytest.fail("The practice page cannot use the physical reports")

    for module, name in [
        (atlas.game, "answer_key"),
        (atlas.runner, "tournament"),
        (atlas, "measured"),
    ]:
        monkeypatch.setattr(module, name, forbidden)
    html, info = atlas.build()
    assert atlas.PAGE.read_bytes() == html
    assert atlas.REPORT.read_bytes() == atlas.runner.signs.p.encode(info)
    assert info["grade"] is None and info["players"] == 0
    assert info["drawings"] == 196 and info["edges"] == 1027 and info["atoms"] == 1979304
    assert info["bytes"] == len(html) < 550000
    assert atlas.MARK not in html and b"default-src 'none'" in html
    assert not re.search(rb"fetch\s*\(|XMLHttpRequest|WebSocket|innerHTML|<script[^>]+src=", html)
    assert len(html.split(b"</script>")) == 3
    d = json.loads(payload(html))
    assert not d["measured"]
    assert d["results"] == dict(players={}, answers=atlas.spring(atlas.game.catalog()))
    assert d["board"] == atlas.game.catalog()
    assert set(d["xy"]) == set(d["rotor"]["changes"]) == set(d["board"]["gears"])
    assert d["rotor"]["notice"] == atlas.source.NOTICE.read_text()


def test_all_carbons_and_hydrogens():
    d = json.loads(payload(atlas.PAGE.read_bytes()))
    rotor = d["rotor"]
    parent = rotor["parent"]
    assert len(parent) == 10127 and set(x[3] for x in parent) == {1, 6}
    assert sorted(d["board"]["labels"]) == sorted(atlas.game.LABELS)
    seen = set()
    for name, row in d["board"]["gears"].items():
        change = rotor["changes"][name]
        assert len(change["drop"]) == len(set(change["drop"]))
        assert change["atoms"] == len(parent) + len(change["caps"]) - len(change["drop"])
        assert set(x[3] for x in change["caps"]) <= {1}
        assert sorted(i for i in change["drop"] if parent[i][3] == 6) == sorted(
            i for k in row["paths"] for i in rotor["chains"][k]
        )
        assert change["sha256"] not in seen
        seen.add(change["sha256"])
        assert change["bonds"] > change["atoms"]
        assert len(row["estimate_udeg"]) == 8
        assert min(row["estimate_udeg"]) >= 20_000 and max(row["estimate_udeg"]) <= 50_000
    assert len(seen) == 196


def test_components_are_drawn_apart():
    d = json.loads(payload(atlas.PAGE.read_bytes()))
    for parts in d["board"]["components"].values():
        for part in parts:
            points = np.array([d["xy"][k] for k in part])
            assert np.max(abs(points)) <= 1000
            dist = np.linalg.norm(points[:, None] - points[None, :], axis=2)
            assert np.min(dist + np.eye(len(part)) * 2001) > 60
            assert all(set(d["board"]["gears"][k]["neighbors"]) <= set(part) for k in part)


def test_coordinates_are_checked_before_rounding():
    pos = np.array([[81.5, 0, -5.75], [82.509, -1.01, -5.748]])
    assert atlas.pack(pos, [6, 1]) == [[0, 0, 0, 6], [101, -101, 0, 1]]
    for x in (1e13, np.nan, -np.inf, 64.01):
        with pytest.raises(ValueError):
            atlas.pack([[81.5, x, -5.75]], [1])
    for bad in ([1, 8], [6], [[1, 6]]):
        with pytest.raises(ValueError):
            atlas.pack(pos, bad)


def test_spring_boundaries_and_missing_pin():
    expected = "01100110"
    values = [19999, 20000, 40000, 40001] * 2
    assert atlas.spring({"gears": {"wheel": {"estimate_udeg": values}}}) == {"wheel": expected}
    with pytest.raises(ValueError, match="Pin"):
        atlas.measured({}, None)


def test_recorded_edition_matches_the_practice_wheels_and_all_force_labels():
    pin = "32e5ba2441040f3e5c109d719a5b9d884fd70917249419bb362bbadbe9331632"
    page, receipt = atlas.build(pin)
    assert atlas.PAGE.with_name("cut-walk-measured.html").read_bytes() == page
    assert atlas.REPORT.with_name(
        "cut-atlas-measured.json"
    ).read_bytes() == atlas.runner.signs.p.encode(receipt)
    assert receipt["players"] == 16 and receipt["grade"] == pin
    measured = json.loads(payload(page))
    practice = json.loads(payload(atlas.PAGE.read_bytes()))
    assert measured["measured"] and not practice["measured"]
    for key in ("board", "rotor", "xy"):
        assert measured[key] == practice[key]
    results = measured["results"]
    labels = atlas.game.read(
        "all-cuts", "59e88c6360b86823d1dd6e85469ad1f6e3185f42576174484c4f19f9cdb12a41"
    )
    expected = {
        name: "".join(
            "1" if labels["results"][name]["directions"][s]["passed"] else "0"
            for s in atlas.game.LABELS
        )
        for name in labels["new"]
    }
    assert results["answers"] == expected
    assert [name for name, bits in expected.items() if bits == "11111111"] == ["one-02"]
    assert expected["four-02-05-10-19"].count("1") == 2
    assert practice["results"]["answers"]["four-02-05-10-19"] == "00000000"
    for paths in results["players"].values():
        assert paths.keys() == expected.keys()
        for name, moves in paths.items():
            best = max(expected[v].count("1") for v in (name, *moves))
            assert best <= results["ceilings"][name]
    assert not re.search(rb"fetch\s*\(|XMLHttpRequest|WebSocket|innerHTML|<script[^>]+src=", page)
