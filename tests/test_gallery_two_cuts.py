"""The blind editor contains both test panels, geometry and no evaluations."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_two_cuts as g


def record():
    raw = g.OUTPUT.read_bytes()
    assert raw.startswith(g.PREFIX) and raw.endswith(b";\n") and b"<" not in raw
    d = json.loads(raw[len(g.PREFIX) : -2])
    assert raw == g.PREFIX + g.b.encode(d) + b";\n"
    return d


def test_exact_inputs_and_no_outcomes():
    g.check()
    source = g.b.read(g.b.PLAN, g.PINS[str(g.b.PLAN)])
    d = record()
    assert set(d) == {
        "version",
        "stock",
        "driver",
        "recipe",
        "source",
        "pair_mDa",
        "panels",
        "core",
        "ring",
        "tips",
        "caps",
        "stages",
        "positions",
        "cad_notice",
    }
    assert d["panels"] == g.questions(source)
    assert d["source"] == g.PINS[str(g.b.PLAN)] and d["recipe"] == g.t.PIN
    assert d["positions"] == [g.orientation(i) for i in range(16)]
    assert d["pair_mDa"] == g.t.MASS
    assert d["cad_notice"] == Path(g.NOTICE).read_text()
    refs = json.loads(g.REPORT.read_bytes())
    assert refs["bytes"] == g.OUTPUT.stat().st_size <= g.MAX
    assert refs["sha256"] == g.digest(g.OUTPUT) and refs["program"] == g.digest(Path(g.__file__))
    assert refs["controls"] == 133 and refs["checks"] == 195 and refs["sources"] == g.PINS
    proof = json.loads(Path("reports/gallery-two-cuts-check.json").read_bytes())
    assert proof["source"] == g.digest(Path("site/carve.js"))
    assert proof["program"] == g.digest(Path("scripts/check_two_cuts_geometry.py"))
    assert proof["receipt"] == g.digest(g.REPORT)
    for split in g.SPLITS:
        item = proof["panels"][split]
        assert item["questions"] == len(d["panels"][split]) == g.p.SIZES[split]
        assert item["answers"] == 16 * item["questions"]
        assert item["pairs"] == item["drawings"] == g.b.DRAWINGS[split]
        assert g.b.fingerprint(item["signatures"])


def test_complete_panels_required():
    source = g.b.read(g.b.PLAN, g.PINS[str(g.b.PLAN)])
    q = deepcopy(source)
    q["drafts"]["test"][1] = q["drafts"]["test"][0]
    with pytest.raises(ValueError):
        g.questions(q)
    for split in g.SPLITS:
        q = deepcopy(source)
        q["drafts"][split].pop()
        with pytest.raises(ValueError):
            g.questions(q)
    q = deepcopy(source)
    q["drafts"]["test"] = q["drafts"]["repeat"] * 4
    with pytest.raises(ValueError):
        g.questions(q)
    source["protocol"] = "0" * 64
    with pytest.raises(ValueError):
        g.questions(source)


def test_rebuild_locally_without_the_workshop_archive():
    d = record()
    lab = g.t.Library(
        g.unpack(d["driver"]),
        g.unpack(d["stock"]),
        np.asarray(d["ring"]),
        np.asarray(d["core"]),
        g.t.load()["references"],
    )
    assert lab.driver.signature() == g.t.S8 and lab.stock.signature() == g.t.H16
    assert d["tips"] == g.tips(lab.band)
    assert d["caps"] == g.caps(lab)
    assert d["stages"] == [list(row) for row in g.STAGES]
    assert lab.band.tolist() == g.t.load()["ring"] and lab.core.tolist() == g.t.load()["core"]
    lookup = {(a, b): v for a, b, *v in d["caps"]}
    for word in ("0" * 16, "0123" * 4, "3210" * 4, "1" * 8 + "2" * 8):
        part = g.recover(lab.stock, lab.band, lab.core, lookup, word)
        assert part.signature() == lab.follower(word).signature()
        assert part.mass_mDa + lab.driver.mass_mDa == g.t.MASS
    changed = deepcopy(d["stock"])
    changed["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        g.unpack(changed)
    with pytest.raises(KeyError):
        g.recover(lab.stock, lab.band, lab.core, {}, "2" * 16)
    bad = lab.band.copy()
    bad[7, 2] = bad[7, 1]
    with pytest.raises(ValueError):
        g.tips(bad)
    bad[7] = bad[10]
    with pytest.raises(ValueError):
        g.tips(bad)


def test_cut_buttons_follow_the_end_view_and_start_coordinates():
    d = record()
    x = g.unpack(d["stock"]).xyz
    for i, row in enumerate(d["tips"]):
        angle = i * np.pi / 8
        points = x[np.array(row)].mean(axis=1)
        center = points.mean(axis=0)
        tangent = (points - center) @ np.array([-np.sin(angle), np.cos(angle), 0])
        assert (tangent > 0).tolist() == [True, False, True, False]
        assert (points[:, 2] > center[2]).tolist() == [False, False, True, True]
    for j, p in enumerate(d["positions"]):
        assert (p["driver"], p["clock"]) == (j % 8, (5 - j) % 16)
        a, b = np.array(p["rotation"])
        assert np.allclose(a, [np.cos(j * np.pi / 4), np.sin(j * np.pi / 4)], rtol=0, atol=1e-14)
        rad = np.pi + (0.5 + p["clock"]) * np.pi / 8
        assert np.allclose(b, [np.cos(rad), np.sin(rad)], rtol=0, atol=1e-14)
