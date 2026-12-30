"""The public reader needs no native contact integrator."""

import numpy as np
import pytest

from atompile import tooth_launches as m


def test_geometry_signature():
    v = dict(
        atomic_numbers=[1, 6],
        positions_angstrom=[[1.1, 0.0, 0.0], [0.0, 0.0, 0.0]],
        bond_index=[[0, 1]],
    )
    sha = m.signature(v)
    w = dict(v, positions_angstrom=[[1.1, 0.0, 0.0], [0.0, 0.0, 0.001]])
    assert sha != m.signature(w)
    for bad in ([], [[0, 2]], [[1, -1]], [[1, 1]], [[0.0, 1.0]], [[1]]):
        with pytest.raises(ValueError):
            m.signature(dict(v, bond_index=bad))


def test_pair_address():
    assert m.key_data(127) == dict(
        code=127, opening=15, motor="torque", start="cold_reverse", tooth=7, register=13, clock=6
    )
    for j in (-1, 128, True):
        with pytest.raises(ValueError):
            m.key_data(j)
    with pytest.raises(ValueError):
        next(m.paired(None, "test"))
    with pytest.raises(ValueError):
        next(m.attempts(None, "train"))
    with pytest.raises(ValueError):
        m.evidence(sha256="a")


def test_forecast_and_decision_have_same_order():
    w = m.trial.REFERENCE
    proposal = "1" * 16

    def estimates(k):
        return m.game.Outcome(k, 0, "a" * 64)

    pool = {proposal: [estimates(b) for b in [1, 2, 5, (1 << 127) | 4]]}
    pred = m.predictions(pool, [proposal])[proposal]
    assert np.flatnonzero(pred["paired"]).tolist() == [2]
    assert np.flatnonzero(pred["matched"]).tolist() == [2, 127]

    def simulated(fails):
        return {
            step: {
                m.pilot.start(j): dict(ok=j != missing, mean_torque_pN_nm=850.0 + i + j)
                for j in range(128)
            }
            for i, (step, missing) in enumerate(zip(m.old.PANELS, fails, strict=True))
        }

    prior = {w: simulated([3, 3])}
    d = {"choices": {"drawings": {proposal: {}}}}
    scores = {proposal: simulated([127, 6])}
    rows = list(m.decisions(d, "new", scores, prior))
    assert len(rows) == 128
    assert (rows[3]["change"], rows[3]["lower_pN_nm"]) == (1, 853.0)
    assert rows[127]["fine"] and not rows[127]["first"]
    assert not rows[6]["fine"] and rows[6]["first"]
    assert [r["code"] for r in rows if r["lower_pN_nm"] is None] == [6, 127]
    assert sum(r["change"] for r in rows) == -1
    with pytest.raises(ValueError, match="starting pair"):
        m.ungroup(d, "new", [])
