"""Independent torque derivative and switching the applied torque at fixed coordinates."""

import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_compliance

    return check_compliance


def test_fd(audit):
    y = np.array([[1.0, 0, 0], [0, 51.0, 0]])

    def energy(t):
        assert np.array_equal(t[0], y[0])
        a = math.atan2(-t[1, 0], t[1, 1])
        return 2.5 * a + 30000 * a**2 + 1e8 * a**3, None

    wide, narrow, refined = audit.finite_difference(energy, y, np.array([False, True]))
    expected = 2.5 * audit.EV_TO_PN_NM
    assert refined == pytest.approx(expected, abs=1e-8)
    assert abs(narrow - expected) < abs(wide - expected)
    assert np.array_equal(y[1], [0, 51, 0])


def test_load_path(audit):
    a = dict(angle_mdeg=10.0, energy_eV=-87.0)
    offset = -1000 / audit.EV_TO_PN_NM * math.radians(0.01)
    b = dict(
        angle_mdeg=20.0,
        energy_eV=-87.0,
        load_pN_nm=1000.0,
        solver=dict(initial_potential_eV=-87 + offset, drop_eV=-offset),
    )
    assert audit.budget(a, b) == pytest.approx(-offset)
    with pytest.raises(ValueError, match="Discontinuous"):
        audit.budget({**a, "angle_mdeg": 0.0}, b)


@pytest.mark.parametrize("follow_up", [False, True])
def test_missing_state(audit, follow_up, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from workshop import lighter_response as extra

    name = "240319-once-279" if follow_up else "updated-240319"
    parent = "updated-240319"
    folder = tmp_path / name if follow_up else tmp_path
    folder.mkdir(exist_ok=True)
    gear = object()
    source = dict(library="pinned")
    data = dict(**source, solver=source, readings={})
    monkeypatch.setattr(audit.c, "inputs", lambda: (dict(bodies=[name]), {}))
    if follow_up:
        monkeypatch.setattr(extra, "plan", lambda: {})
        monkeypatch.setattr(
            extra, "drawings", lambda _: ({name: gear}, {name: dict(source=parent)})
        )
        monkeypatch.setattr(extra, "report", lambda *_: data)
    else:
        monkeypatch.setattr(audit.c, "report", lambda *_: data)
        monkeypatch.setattr(
            audit.c.f,
            "fleet",
            lambda: {name: SimpleNamespace(machine=SimpleNamespace(follower=gear))},
        )
    for i in range(8):
        audit.c.state_file(folder, parent, i).touch()
    with pytest.raises(ValueError, match="point inventory"):
        audit.inventory(data, tmp_path, follow_up)
    audit.c.state_file(folder, parent, 8).touch()
    assert audit.inventory(data, tmp_path, follow_up) == ("pinned", {name: (gear, folder, parent)})
    (folder / "leftover.bin").touch()
    with pytest.raises(ValueError, match="inventory"):
        audit.inventory(data, tmp_path, follow_up)
