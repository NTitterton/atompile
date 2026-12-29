"""Start the same physical gear through a full indexed turn."""

import numpy as np
import pytest

from nanollm.workshop import tooth_motion as r


def test_locked_identity_and_registration():
    p, stamp = r.identity(False)
    assert sorted(p["motion"].values())[0] in stamp["names"]
    assert len(stamp["names"]) == 10
    assert len(list(r.scoring.cases(stamp["names"]))) == 320
    name = p["motion"]["period-16"]
    mesh = r.p.assembly(name)[0]
    for j in range(16):
        start, register, clock = r.scoring.indices(j)
        case = next(r.f.cases(2, start))[-1]
        rig = r.Rig(name, mesh, j)
        assert rig.vector[-1] == register
        pair, mount, requested = r.m.rows.setup(rig, case, r.f.mode("5fs"))
        shifted, d, h, k = r.m.rows.duty.prepare(pair, mount, requested)
        assert k == clock
        moved = shifted.place(shifted.poses(0, k, d, h))
        original = mesh.place(r.q.t.coordinates(mesh, j, 0))
        for a, b in zip(moved, original, strict=True):
            np.testing.assert_allclose(a.xyz, b.xyz, rtol=0, atol=4e-13)
            np.testing.assert_array_equal(a.numbers, b.numbers)


def test_wrong_phase_and_path(tmp_path):
    k = ("5fs", 2, "0" * 16)
    assert r.path(tmp_path, "repeat", k).name == "5fs.2." + "0" * 16 + ".json.gz"
    with pytest.raises(ValueError):
        r.path(tmp_path, "pack", k)
    with pytest.raises(ValueError):
        r.path(tmp_path, "measure", ("5fs", 13, "../escape"))
    with pytest.raises(ValueError):
        r.path(tmp_path, "measure", ("2fs", 13, "1" * 16))
    with pytest.raises(ValueError):
        r.inventory(tmp_path, "repeat", dict(names=["0" * 16]))
    with pytest.raises(ValueError):
        r.group(k, [])


def test_disallow_changed_spec():
    p, _ = r.identity(False)
    for key in ["span_A", "pitch_ps", "support_nN", "supply_cap_eV", "register", "pitches"]:
        with pytest.raises(ValueError):
            r.scoring.validate(p, {**r.f.settings(), key: 0})
    with pytest.raises(ValueError):
        r.scoring.unpack(p, r.f.settings(), [])
