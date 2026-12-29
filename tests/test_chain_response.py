"""Direct checks of chain elimination and response to both edits at once."""

import numpy as np
import pytest

from nanollm.workshop import chain_response as cr
from nanollm.workshop import sector_answers as a
from nanollm.workshop import sector_inputs as q
from nanollm.workshop import sectors


def test_condensed_energy():
    rng = np.random.default_rng(1806)
    a0 = rng.normal(size=(21, 9))
    f = rng.normal(size=(21, 8))
    reduced = cr.condense(a0, f)
    assert reduced.shape == (12, 8)
    for x in rng.normal(size=(5, 8)):
        u = np.linalg.lstsq(a0, -f @ x, rcond=None)[0]
        assert np.sum((reduced @ x) ** 2) == pytest.approx(np.sum((a0 @ u + f @ x) ** 2), rel=2e-14)
    with pytest.raises(ValueError):
        cr.condense(a0 * 0, f)


def test_simultaneous_updates():
    rng = np.random.default_rng(703)
    fixed = rng.normal(size=(15, 10))
    remove = rng.normal(size=(5, 10))
    add = rng.normal(size=(7, 10))
    f = rng.normal(size=(10, 8))
    h = fixed.T @ fixed + remove.T @ remove
    g = np.linalg.inv(h)
    u = g @ f
    base = np.sum(f * u, axis=0)
    terms = ((remove @ g @ remove.T, remove @ u), (add @ g @ add.T, add @ u))
    result = cr.step(base, *terms, remove @ g @ add.T)
    full = np.linalg.solve(fixed.T @ fixed + add.T @ add, f)
    np.testing.assert_allclose(result, np.sum(f * full, axis=0), rtol=1e-12, atol=1e-14)
    uncoupled = cr.step(base, *terms, np.zeros((5, 7)))
    assert np.max(np.abs(uncoupled - result)) > 1e-3


def test_removal_alone_can_be_singular():
    change = np.eye(3)
    loads = np.eye(3)
    # Replacing every spring by an identical spring leaves the answer unchanged.
    np.testing.assert_allclose(cr.step(np.ones(3), (change, loads), (change, loads), change), 1.0)
    with pytest.raises(np.linalg.LinAlgError):
        cr.step(np.ones(3), (change, loads), (change, loads), 0 * change)


def test_original_training_responses():
    row = q.read(q.MOVES)["train"][0]
    pts = q.read(a.measurements("train"))[0]
    assert pts["id"] == row["id"] == "opening.0004"
    z = cr.Transfer(np.asarray(row["body_carbons"]))
    ms = [q.edit(x) for x in row["options"]]
    scores, checks = z.paired(ms, width=24)
    assert checks["skew"] < 1e-10 and 0 < checks["selected"] < checks["dof"]
    expected = np.array([p["stiffness_A2"] for p in pts["points"]])
    np.testing.assert_allclose(1 / z.base, expected[0], rtol=2e-10)
    np.testing.assert_allclose(scores, expected[1:], rtol=2e-10)
    reverse, _ = z.paired(ms[::-1], width=15)
    np.testing.assert_allclose(reverse, scores[::-1], rtol=2e-10)
    for wrong in ([], ms + [ms[0]], [ms[0].reversed()]):
        with pytest.raises(ValueError):
            z.paired(wrong)


def test_affected_springs_that_need_both_sets():
    # A removed site and a restored site can be second neighbors. Exclude
    # their cross spring, even though it would appear on restoring first.
    row = q.read(q.MOVES)["train"][50]
    assert row["id"] == "opening.0268"
    ids = np.array(row["body_carbons"])
    m = q.p.Exchange((76, 77, 80, 83, 84, 87, 88, 90), (94, 95, 97, 98, 101, 102, 105, 107))
    adj = q.p.graph()
    around = {n for k in m.remove for n in adj[k]}
    assert any(around.intersection(adj[k]) for k in m.fill)
    _, body = q.c.stock()
    trial = body.build(m.indices(ids)).part
    transfer = cr.Transfer(ids)
    scores, checks = transfer.paired([m])
    assert checks["blocks"] == 2
    np.testing.assert_allclose(scores[0], sectors.measure(trial)["stiffness_A2"], rtol=2e-10)


def test_compliant_parent_requires_refining_inverse_columns():
    row = q.read(q.MOVES)["train"][91]
    assert row["id"] == "opening.0476"
    direct = q.read(a.measurements("train"))[91]["points"]
    assert direct[0]["checks"]["initial_work"] > 1e-9
    result = np.asarray([pt["stiffness_A2"] for pt in direct[1:]])
    parent = np.asarray(direct[0]["stiffness_A2"])
    transfer = cr.Transfer(np.asarray(row["body_carbons"]))
    got, report = transfer.paired([q.edit(o) for o in row["options"]])
    assert report["skew"] < 1e-12
    np.testing.assert_allclose(got, result, rtol=1e-10, atol=0)
    assert np.max(np.abs(got - result) * 1e6 / parent) < 0.0001
    np.testing.assert_array_equal(
        np.rint((got / parent - 1) * 1e6), np.rint((result / parent - 1) * 1e6)
    )
