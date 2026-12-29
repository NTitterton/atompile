"""Cross-check both interpolation paths on angles from the old grid."""

import numpy as np
import pytest

from nanollm.workshop import angle_search as u


def test_meta():
    cfg = u.config()
    assert u.q.INTERVALS == 512 and u.q.SIZE == 4096
    assert len(u.blocked()) == 17619
    assert cfg["mixed"] == u.a.scan.PICK
    assert u.t.lag_grid(True)[700] == 0


def test_reference_grid():
    if not u.t.parts.LIBRARY.exists():
        pytest.skip("Build contact kernels")
    word = u.game.NOMINAL["nominal-indexed"]
    mesh, desc = u.p.assembly(word)
    assert desc["name"] == word and desc["mass_mDa"] == u.a.m.MASS
    ids = [0, 56, 93, 185, 234, 244, 250]
    data = [u.point(idx * 16, False) for idx in ids]
    assert data == [u.point(idx * 16, True) for idx in ids]
    actual = u.q.at(data, word)
    turns = np.asarray(ids) / 16
    lags = u.t.lag_grid(True)
    fields = mesh.contacts(u.t.coordinates(mesh, turns[:, None], lags))
    reference = u.f.interpolate(lags, fields, [925, -925], mesh.follower.period)
    np.testing.assert_array_equal(actual, reference)


def test_pack(tmp_path):
    item = tmp_path / "drawing.json.gz"
    doc = dict(score=[1, 3, 8])
    note = u.write(doc, item, False, 1)
    assert note["payload"] == u.a.stamp(doc)
    assert note == u.write(doc, item, True, 1)
    with pytest.raises(ValueError):
        u.write({}, item, True, 1)
    with pytest.raises(ValueError):
        u.decode(item, 3)
    with pytest.raises(ValueError):
        u.write(dict(items=list(range(100))), item, False, 1, 20)


def test_two_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(u, "header", lambda: {"fake": True})
    monkeypatch.setattr(u.q, "SIZE", 64)
    monkeypatch.setattr(u, "point", lambda i, v: dict(index=i))
    u.scan.write_once(tmp_path / "inputs.json", u.a.WRITE(u.header()), False)
    items = [u.block((tmp_path, i, False, 1)) for i in range(2)]
    assert items == [u.block((tmp_path, i, True, 1)) for i in range(2)]
    u.scan.write_once(tmp_path / "first.json", u.a.WRITE(items), False)
    with pytest.raises(ValueError):
        u.collect(tmp_path)
    u.scan.write_once(tmp_path / "repeat.json", u.a.WRITE(items), False)
    assert u.collect(tmp_path) == [dict(index=i) for i in range(64)]
    monkeypatch.setattr(u, "point", lambda i, v: dict(index=i + 1))
    with pytest.raises(ValueError):
        u.block((tmp_path, 0, True, 1))
