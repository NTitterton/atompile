"""Check the full-precision labels and unpack every displayed atom independently."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import return_view

    return return_view


def unpack(data, kind="u1"):
    return np.frombuffer(base64.b64decode(data, validate=True), dtype=kind)


def vectors(s, n):
    if s is None:
        return np.zeros((n, 3))
    components = []
    value, power = 0, 1
    for byte in base64.b64decode(s, validate=True):
        value += (byte % 128) * power
        if byte >= 128:
            power *= 128
            continue
        components.append((-1 - value // 2) if value % 2 else value // 2)
        power, value = 1, 0
    assert power == 1
    return np.reshape(components, (n, 3)) * 0.0001


def test_small_displacements(view):
    x = np.array([[0.0, -3.2767, 3.2767], [-0.0064, 0.0064, 0.0063]])
    np.testing.assert_allclose(vectors(view.motion(x), 2), x, rtol=0, atol=1e-15)
    assert view.motion(x * 1e-6) is None
    for v in (np.inf, np.nan, -3.4):
        with pytest.raises(ValueError):
            view.motion(np.array([[1, 0, v]]))
    with pytest.raises(ValueError):
        view.integers(np.array([68]), 500)
    with pytest.raises(ValueError):
        view.pack([1.5], "u1")
    assert unpack(view.zones([0.0, 0.01, 0.1, 0.4, 1.0, 1.01, 0.011])).tolist() == [0, 33, 67, 1]


def test_page(view):
    raw = view.PAGE.read_bytes()
    contents = raw.decode()
    book = json.loads(contents.split('id="data">')[1].split("</script>")[0])
    assert view.build(book) == raw
    assert len(raw) < 1_000_000
    assert all(term not in contents for term in ("{{", "script src=", "fetch(", "XMLHttpRequest"))
    assert book["report"] == view.digest(view.PRIOR) == view.SEAL
    assert book["study"] == view.DATA
    assert book["id"] == view.TRIAL
    assert set(book["frames"]) == set(view.STEPS)
    n = book["n"]
    assert n == 10014
    flags = unpack(book["flags"])
    base = unpack(book["base"], "<i2").reshape(n, 3) / 500
    edges = unpack(book["bonds"], "<u2").reshape(-1, 2)
    assert len(edges) == book["edges"] == 14916
    assert np.all(np.bincount(edges.ravel()) == np.where(flags & 1, 4, 1))
    assert np.max(np.abs(base)) < 54
    sectors = (flags // 2) % 8
    hits = (flags & 16) > 0
    assert np.all(flags[hits] & 1)
    assert set(sectors[hits]) == {0, 4}
    result = json.loads(view.PRIOR.read_bytes())["outcomes"]["direct"]["results"][view.TRIAL]
    tol = 0.000087
    changed = []
    for k, trial in book["frames"].items():
        assert trial["returned"] is result[k]["passes"][1]
        if not trial["returned"]:
            changed.append(k)
        np.testing.assert_equal(trial["released"]["energy"], result[k]["change_eV"])
        mask = hits & (sectors == int(k[0]))
        for stage in ("held", "released"):
            item = trial[stage]
            delta = vectors(item["motion"], n)
            d = np.linalg.norm(delta, axis=1)
            assert abs(d.max() - item["maximum"]) <= tol
            assert abs(d[item["peak"]] - item["maximum"]) <= tol
            assert abs(d[item["carbon"]] - item["carbon_max"]) <= tol
            assert abs(d[(flags & 1) == 1].max() - item["carbon_max"]) <= tol
            assert mask.sum() == item["affected"]
            assert abs(d[mask].max() - item["pushed_max"]) <= tol
            data = unpack(item["bins"])
            bins = np.column_stack([data % 16, data // 16]).ravel()
            assert np.sum(bins >= 2) == item["beyond"]
            bounds = np.array([0, 0.01, 0.1, 0.4, 1, np.inf])
            assert np.all((d >= bounds[bins] - tol) & (d <= bounds[bins + 1] + tol))
            if d.any():
                w = np.bincount(sectors, d * d)
                np.testing.assert_allclose(w / w.sum(), item["share"], atol=0.0001, rtol=0)
    assert set(changed) == {"0.1000", "4.500", "4.1000"}
    r = book["frames"]["0.1000"]["released"]
    assert (r["peak"], r["carbon"], r["beyond"], r["affected"]) == (9680, 206, 4189, 219)
    assert round(100 * r["share"][4], 1) == 71.1
    assert round(100 * r["axial"], 2) == 0.84
