"""Exercise the original-to-returned displacement and all three observation frames."""

from pathlib import Path

import numpy as np
import pytest

from atompile import rim_recovery as r


def test_anchor_and_loaded():
    z = np.array([6, 6, 1])
    x = np.array([[0.0, 0, 0], [45.0, 0, 0], [46.0, 0, 0]])

    def state(n):
        v = x.copy()
        v[1:, 1] += n
        return np.hstack((v, np.zeros_like(v)))

    def record(t, change):
        amp = t / r.flex.EV_TO_PN_NM
        return dict(
            shift=change / 45.0,
            max_departure_A=abs(change),
            max_relaxation_A=abs(change) if t else 0.0,
            nominal_pN_nm=t,
            energy_eV=0.0,
            external_force_pN=[0.0, 10 * t / 45, 0.0],
            free_norm_eV_A=abs(amp / 45),
            internal_net_eV_A=0.0,
            internal_moment_eV=0.0,
            axial_pN_nm=t,
            balance_eV_A=abs(amp / 45),
            moment_error_pN_nm=abs(t),
        )

    first = record(0, 0.0)
    loaded = record(500, 0.1)
    final = record(0, -0.1)
    assert (
        r.contrast(z, x, 0, state(0), state(0.1), state(0), first, loaded, final)["released_shift"]
        == 0
    )
    with pytest.raises(ValueError):
        r.contrast(z, x, 0, state(0), state(0.1), state(0.01), first, loaded, final)


def test_original_sides(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import grade_rim_release as g

    _, data = g.sim.lookup("direct")
    decisions = {k: [True] * 3 for k in data["responses"]}
    rows = g.edits("direct", decisions, data["comparisons"])
    assert len(rows["both_arcs"]) == len(rows["with_parent_and_edit"]) == 7
    decisions["updated.240317.0412.parent"][1] = False
    assert len(g.edits("direct", decisions, data["comparisons"])["with_parent_and_edit"]) == 4
    with pytest.raises(ValueError):
        g.edits("direct", decisions, {})
