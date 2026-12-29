"""Replay the displayed path and check every original atom and cap."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_paths_view

    return body_paths_view


def decode(x, dtype="<i2"):
    return np.frombuffer(base64.b64decode(x, validate=True), dtype=dtype)


def test_saturate_and_pack(view):
    values = np.array([-1.0, 0.0, 0.002, 0.02, 0.2, 1.0])
    expected = [0, 1, 1, 128, 255, 255]
    assert decode(view.pack(view.energies(values), "u1"), "u1").tolist() == expected
    with pytest.raises(ValueError):
        view.pack([0.5], "<i2")


def test_public_sequences(view):
    html = view.FILE.read_text()
    assert html == view.build()
    assert "Permission is hereby granted" in html and "<script src" not in html
    data = json.loads(
        html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    )
    for name, expected in data["reports"].items():
        assert view.check.test.initial.digest(Path("reports") / name) == expected
    driver, body = view.c.stock()
    stock = decode(data["atoms"]).reshape(-1, 4)
    assert np.array_equal(stock[:, 0], body.z)
    np.testing.assert_allclose(stock[:, 1:] / 500.0, body.xyz, rtol=0, atol=0.001000001)
    assert np.array_equal(decode(data["editable"]), body.sites)
    original = data["original"]
    assert original["predicted"] == original["measured"] == 1.0
    assert original["carbon"] == 0 and not original["removed"] and not original["caps"]
    assert len(data["options"]) == 5
    doc = view.check.selection()
    mechanical = json.loads(view.LATEST.read_bytes())
    for index, q in enumerate(data["options"]):
        assert len(q["items"]) == 2
        for item, arm in zip(q["items"], view.t.ARMS, strict=True):
            frames = item["steps"]
            if index < 3:
                key = str(view.t.SEEDS[index])
                best = doc["searches"][arm][key]["choice"]
                if best is None:
                    assert not frames
                    continue
                assert [f["proposal"] for f in frames] == best["path"]
                measurement = mechanical["decisions"][arm][key].get("measured")
                assert frames[-1]["measured"] == (measurement[0] if measurement else None)
            else:
                assert len(frames) == 1
            prev = set()
            for j, f in enumerate(frames):
                if j < len(frames) - 1:
                    assert f["measured"] is None
                lost = decode(f["removed"])
                ids = lost[body.z[lost] == 6]
                assert prev < set(ids)
                prev = set(ids)
                assert len(ids) == f["carbon"]
                assert f["spokes"] == view.routes().direct(ids)
                cut = body.build(ids)
                assert np.array_equal(lost, cut.removed)
                caps = decode(f["caps"]).reshape(-1, 4)
                assert np.array_equal(caps[:, 0], cut.caps[:, 0])
                np.testing.assert_allclose(
                    caps[:, 1:] / 500.0, cut.part.atoms.xyz[-len(caps) :], rtol=0, atol=0.001000001
                )
                assert f["atoms"] == len(cut.part.atoms) == len(stock) - len(lost) + len(caps)
                assert f["mass"] == view.c.mass(driver.atoms) + view.c.mass(cut.part.atoms)
                field = decode(f["field"], "u1")
                assert len(field) == len(body.sites) - len(ids)
                assert np.all(field > 0)
                _, scores = view.t.shares(body, cut)
                assert np.array_equal(field, view.energies(scores[~np.isin(body.sites, ids)]))
