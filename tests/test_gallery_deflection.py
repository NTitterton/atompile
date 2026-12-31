"""Presentation rounding never changes a reported contact or a scientific conclusion."""

import base64
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_deflection as g


@pytest.mark.parametrize("value", [-32768, -200, -128, -127, -1, 0, 1, 127, 128, 256, 32767])
def test_offsets(value):
    a = np.array([[value, 0, -127.3], [127.4, 0.5, -1.9]]) * g.STEP
    raw, error = g.offsets(a)
    result = g.decode(2, raw)
    assert len(base64.b64decode(raw)) == (8 if abs(value) >= 128 else 6)
    np.testing.assert_allclose(result, a, rtol=0, atol=g.STEP / 2 + 1e-12)
    assert error <= math.sqrt(3) * g.STEP / 2 + 1e-12


@pytest.mark.parametrize(
    "raw", [b"", b"\x00\x00", b"\0\0\x80", b"\0\0\x80\0", b"\x80\1\0\0\0", b"\0\0\0\0"]
)
def test_bad_component(raw):
    with pytest.raises(ValueError):
        g.decode(1, base64.b64encode(raw))


def test_reject_bad_vector():
    for x in (np.empty((0, 3)), np.empty((1, 6)), np.full((2, 3), np.nan), np.array([[0, 0, 4.0]])):
        with pytest.raises(ValueError):
            g.offsets(x)


def test_check_movie():
    key = ("a", 7, "b", "c")
    f = np.array([[0.75, 1.0, 2.0, 3.5]], dtype="<f8")
    item = dict(
        source="a",
        position=7,
        direction="b",
        alignment="c",
        time_ps=0.75,
        driver_rad=1.0,
        follower_rad=2.0 + g.movies.BIAS,
        rigid_nN=3.5,
        trace_sha256="expected",
    )
    panel = dict(trace="expected", windows=[dict(peak_ps=0.75, peak_nN=3.5)])
    clip = dict(drawing="a", grades={"1.25fs": panel}, frames=base64.b64encode(f.tobytes()))
    assert g.launch(item, {key: clip}) == 0
    for k in ("time_ps", "driver_rad", "follower_rad", "rigid_nN", "trace_sha256"):
        with pytest.raises(ValueError):
            g.launch({**item, k: 14}, {key: clip})
    with pytest.raises(ValueError):
        g.launch(item, {key: {**clip, "frames": base64.b64encode(f.tobytes() * 2)}})


def test_checked_archive():
    if not g.RECEIPT.exists():
        pytest.skip("Awaiting checked contact displacements")
    note = json.loads(g.RECEIPT.read_bytes())
    assert g.digest(g.OUTPUT) == note["sha256"]
    assert g.digest(g.study.OUT) == note["source"]
    assert g.digest(g.study.BASE) == note["reference"]
    assert g.digest(g.movies.OUT) == note["launches"]
    assert g.digest(Path(g.__file__)) == note["exporter"]
    assert note["version"] == g.VERSION and note["step_A"] == g.STEP
    assert note["max_error_A"] <= math.sqrt(3) * g.STEP / 2 + 1e-12
    assert note["bytes"] == g.OUTPUT.stat().st_size <= g.LIMIT
    source = g.movies.existing(g.OUTPUT, g.PREFIX)
    truth = g.study.source.read(g.study.RAW, g.study.LIMIT)
    moves = sites = 0
    assert len(source["trials"]) == note["trials"] == 256
    for r, detail in zip(source["trials"], truth, strict=True):
        for key, val in detail.items():
            if key in r:
                assert r[key] == val
        obs = r["observed"]
        if obs is None:
            assert detail["metrics"] is None and (r["flags"] or r["checks"])
            continue
        moves += 1
        assert not r["flags"] and not r["checks"]
        assert obs["follower"] == detail["motion"]["isolated"]["follower"]
        assert obs["driver"] == detail["motion"]["isolated"]["driver"]
        assert obs["excess_eV"] == detail["metrics"]["excess_eV"]
        q = source["shapes"][r["drawing"]]
        n = q["driver"]
        sites += q["atoms"]
        fields = g.decode(q["atoms"], obs["shift"])
        for name, a in (("driver", fields[:n]), ("follower", fields[n:])):
            shift = np.linalg.norm(a, axis=1)
            stats = obs[name]
            assert abs(shift.max() - stats["largest"]["shift_A"]) <= note["max_error_A"] + 1e-12
            assert (
                abs(shift[stats["carbon_site"]] - stats["max_carbon_A"])
                <= note["max_error_A"] + 1e-12
            )
    assert moves == note["valid"] and sites == note["sites"]


def test_prepared_forces_and_flags():
    from scripts.workshop import gallery_support as support

    raw = g.movies.existing(support.OUTPUT, support.PREFIX)
    assert raw["shifts"] == g.digest(g.OUTPUT)
    assert raw["frozen"] == g.digest(support.study.FROZEN)
    old = g.movies.existing(g.OUTPUT, g.PREFIX)["trials"]
    path = support.study.raw_path(support.study.FROZEN)
    first = g.study.source.read(path, support.study.LIMIT)
    assert raw["rows"] == support.join(old, first)
    assert len([r for r in raw["rows"] if r["support"] is None]) == 18
    assert any(
        not r["observed"] and s["support"] is not None
        for r, s in zip(old, raw["rows"], strict=True)
    )
    assert any(
        r["observed"] and s["support"] is None for r, s in zip(old, raw["rows"], strict=True)
    )
    for item in [
        dict(id=2),
        dict(drawing="unknown"),
        dict(B_nN=-3.0),
        dict(flags=["gap"]),
        dict(B_nN=None),
    ]:
        with pytest.raises(ValueError):
            support.join(old, [{**first[0], **item}, *first[1:]])
    with pytest.raises(ValueError):
        support.join(old[:128], first[:128])
