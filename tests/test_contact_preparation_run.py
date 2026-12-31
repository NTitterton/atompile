"""Check identities, clamping, engine cross-checks and saved inputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.workshop import contact_preparation as r


def test_plan():
    k = r.settings()
    assert k["primary"] == "both-34-042" and k["poses"] == 256
    assert r.schedule("frozen") == list(range(256))
    assert r.schedule("holds") == list(range(0, 128, 2))
    with pytest.raises(ValueError):
        r.grade.inputs(dict(k, primary="ring-94"))


def test_fixed_hubs():
    part = SimpleNamespace(z=np.array([6, 1]), hub=np.array([True, False]))
    x = np.arange(12, dtype=np.float64).reshape(4, 3)
    f = r.job.Prepared(part, part, np.array([81.5, 0, -5.75]), x)
    out = f.positions(f.zeros())
    assert np.array_equal(out, x)
    q = np.arange(7, dtype=np.float64)
    with pytest.raises(ValueError):
        f.positions(q)
    q[-1] = 0
    y = f.positions(q)
    assert np.array_equal(y[f.hub], x[f.hub])
    assert np.array_equal(y[~f.hub] - x[~f.hub], q[:-1].reshape(2, 3))
    assert np.array_equal(out, x)


def test_measurement():
    entry = dict(id=0, source="a", drawing="b", position=0, direction="d", alignment="x")
    end = dict(angle_rad=0.0, connectivity=dict(lost=0, inner=0), force_eV_A=[1.0, 0.0, 0.0])
    info = dict(energy_eV=1.25, reactive=0, gap=0.85)
    obs = dict(
        state="a" * 64,
        energy_eV=5.25,
        start=dict(
            contact=info,
            driver=end,
            follower=end,
            net_eV_A=0.0,
            moment_eV=0.0,
            contact_error_nN=0.0,
            contact_error_pN_nm=0.0,
        ),
    )
    cfg = r.settings()
    result = r.grade.measurement(cfg, entry, info, 4.0, obs)
    assert not result["flags"] and result["B_nN"] == r.grade.force.NN
    bad = r.grade.measurement(cfg, entry, info, 4.01, obs)
    assert bad["flags"] == ["energy_error_eV"] and bad["B_nN"] is None
    with pytest.raises(ValueError):
        r.grade.measurement(cfg, entry, dict(info, energy_eV=1.26), 4.0, obs)


@pytest.mark.parametrize("dest", [r.FROZEN, r.PREPARED])
def test_stored(dest):
    if not dest.exists():
        pytest.skip("Awaiting the prepared contact measurements")
    doc = json.loads(dest.read_bytes())
    raw = r.raw_path(dest)
    trials = r.store.read(raw, r.LIMIT)
    assert doc["rules"] == r.grade.PIN and doc["payload"] == r.grade.score.stamp(trials)
    assert doc["archive"] == r.digest(raw) and doc["passes"] == 2
    assert [t["id"] for t in trials] == r.schedule("frozen" if dest == r.FROZEN else "holds")
    if dest == r.PREPARED:
        assert doc["frozen"] == r.digest(r.FROZEN)
    assert sum(item["matched"] + len(item["missing"]) for item in doc["groups"].values()) == len(
        trials
    )
