"""Audit the compact gear image against both source reports and the two references."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def gallery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import settling

    return settling


def unpack(s, kind="u1"):
    return np.frombuffer(base64.b64decode(s, validate=True), kind)


def diff(data, n):
    if data is None:
        return np.zeros((n, 3))
    values = []
    m = 0
    j = 0
    for b in base64.b64decode(data, validate=True):
        m |= (b & 127) << j
        if b & 128:
            j += 7
        else:
            values.append((m >> 1) ^ -(m & 1))
            m = j = 0
    assert j == 0
    return np.reshape(values, (n, 3)) / 10000


def read(gallery):
    raw = gallery.PAGE.read_bytes()
    data = json.loads(raw.decode().split('id="data">')[1].split("</script>")[0])
    assert gallery.build(data) == raw and len(raw) < 800000
    assert not any(w in raw for w in (b"{{", b"fetch(", b"script src=", b"XMLHttpRequest"))
    assert data["gear"] == gallery.GEAR and data["reports"] == gallery.PINS
    return data


def test_details(gallery):
    doc = read(gallery)
    n = doc["n"]
    flags = unpack(doc["flags"])
    assert n == len(flags) == 10894
    assert doc["mass"] == 130736706
    z = np.where(flags & 1, 6, 1)
    assert np.all(z[(flags & 16) > 0] == 6)
    assert set(((flags[(flags & 16) > 0] // 2) % 8).tolist()) == {0, 4}
    links = unpack(doc["bonds"], "<u2").reshape(-1, 2)
    assert len(links) == doc["edges"] == 16412
    assert np.array_equal(np.bincount(links.ravel()), np.where(z == 1, 1, 4))
    assert doc["pair"] == [6200, 6155]
    assert doc["sites"] == [2608, 2622, 2624, 2688, 2689, 2703, 6153, 6155, 6190, 6200]
    assert doc["sites"] == gallery.local_sites(links.tolist(), z)
    assert not any(set(v) == {6200, 6155} for v in links)
    assert np.isin(links, doc["sites"]).all(1).sum() == 8
    with pytest.raises(ValueError):
        gallery.local_sites(links.tolist(), np.full_like(z, 6))
    with pytest.raises(ValueError):
        gallery.build({"caption": "</script>"})


def test_frames(gallery):
    doc = read(gallery)
    n = doc["n"]
    a, b = doc["cycles"]
    assert a["release"]["key"] == b["zero"]["key"]
    assert a["release"]["gap"] == b["zero"]["gap"]
    assert a["release"]["xyz"] == b["zero"]["xyz"]
    assert len({q[k]["key"] for q in (a, b) for k in ("zero", "load", "release")}) == 5
    flags = unpack(doc["flags"])
    sector = (flags // 2) % 8
    carbon = (flags & 1) > 0
    unit = unpack(doc["base"], "<i2").reshape(n, 3) / 500
    initial_shift = diff(a["release"]["step"]["motion"], n)
    tol = 0.000087
    for i, (row, grade) in enumerate(zip(doc["cycles"], gallery.grades(), strict=True)):
        assert row["passed"] == grade["passed"] == bool(i)
        assert row["actual"] == grade["actual_pN_nm"]
        assert abs(row["angle"] - grade["along_mdeg"]) < 1e-10
        assert abs(row["release"]["step"]["maximum"] - grade["back"]["max_A"]) < 1e-12
        assert row["release"]["step"]["energy"] == grade["back"]["change_eV"]
        for k in ("zero", "load", "release"):
            here = row[k]
            xyz = np.array(here["xyz"])
            left, right = (doc["sites"].index(j) for j in doc["pair"])
            assert abs(np.linalg.norm(xyz[left] - xyz[right]) - here["gap"]) < 1e-12
            if k == "zero":
                np.testing.assert_allclose(
                    (unit + i * initial_shift)[doc["sites"]], xyz, atol=0.001051, rtol=0
                )
                continue
            assert ("absolute" in here) == bool(i)
            branch = diff(here["step"]["motion"], n)
            all_shifts = diff(here.get("absolute", here["step"])["motion"], n)
            np.testing.assert_allclose(
                all_shifts, branch + i * initial_shift, atol=0.000151, rtol=0
            )
            np.testing.assert_allclose(
                (unit + all_shifts)[doc["sites"]], xyz, atol=0.001051, rtol=0
            )
            for kind, origin, delta in (
                ("step", row["zero"], branch),
                ("absolute", a["zero"], all_shifts),
            ):
                if kind not in here:
                    continue
                ref = here[kind]
                np.testing.assert_allclose(
                    delta[doc["sites"]], xyz - np.array(origin["xyz"]), atol=0.0000501, rtol=0
                )
                length = np.linalg.norm(delta, axis=1)
                classes = unpack(ref["classes"])
                assert len(classes) == n and np.max(classes) <= 3
                cut = np.array([0, 0.01, 0.05, 0.10, np.inf])
                assert np.all((length >= cut[classes] - tol) & (length <= cut[classes + 1] + tol))
                assert np.sum(classes > 0) == ref["outside"]
                assert np.sum((classes > 0) & carbon) == ref["carbons"]
                assert np.bincount(sector[classes > 0], minlength=8).tolist() == ref["sectors"]
                assert abs(length.max() - ref["maximum"]) < tol
                assert abs(length[ref["peak"]] - ref["maximum"]) < tol
                assert abs(length[carbon].max() - ref["carbon_max"]) < tol
                assert (
                    carbon[ref["carbon"]] and abs(length[ref["carbon"]] - ref["carbon_max"]) < tol
                )
                if length.any():
                    total = np.sum(length**2)
                    np.testing.assert_allclose(
                        np.bincount(sector, length**2) / total, ref["squared"], atol=0.00025, rtol=0
                    )
                    assert abs(np.sum(delta[:, 2] ** 2) / total - ref["axial"]) < 0.00025
    first = a["release"]["step"]
    assert first["outside"] == b["release"]["absolute"]["outside"] == 952
    assert sum(first["sectors"][3:5]) == 888 and first["carbons"] == 553
    assert round(first["axial"] * 100, 2) == 78.95
    assert (first["peak"], first["carbon"]) == (6200, 2744)
    assert b["release"]["step"]["outside"] == 0
    assert b["release"]["step"]["maximum"] < 4e-8
    assert round(a["zero"]["gap"], 5) == 1.93850
    assert round(a["release"]["gap"], 5) == round(b["release"]["gap"], 5) == 1.99059
