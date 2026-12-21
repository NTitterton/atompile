import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from nanollm.gears import beam, carve, league
from nanollm.gears.compliance import bushing_mask
from nanollm.gears.parts import REFERENCE

CONFIG = json.loads(Path("configs/tooth.json").read_bytes())


def test_parameter_gradient_includes_uniform_mix_and_entropy():
    f = league.encoding([0, 3, 7, 11, 26, 59, 60])
    model = league.Distribution.new(f)
    model.parameters[:] = np.linspace(-0.4, 0.2, len(model.parameters))
    ids = np.array([0, 1, 3, 3, 1, 4, 6, 0])
    reward = league.duel([0.6, -0.3, 0.2, 0.2, -1, -0.91, 0.2, 0.19])
    assert (reward.reshape((-1, 2)).sum(1) == 0).all()
    expected = model.gradient(ids, reward, 0.13, 0.05)

    def objective():
        _, p = model.policy(0.13)
        return np.mean(np.log(p[ids]) * reward) - 0.05 * (p * np.log(p)).sum()

    for i in range(len(model.parameters)):
        model.parameters[i] += 1e-6
        high = objective()
        model.parameters[i] -= 2e-6
        low = objective()
        model.parameters[i] += 1e-6
        assert (high - low) / 2e-6 == pytest.approx(expected[i], abs=2e-9)


def test_equal_budgets_and_reserved_initial_engagement():
    arms = [league.Policy(CONFIG, [0, 1, 2], k) for k in CONFIG["arms"]]
    start = [p.propose(913, 0) for p in arms]
    assert start[0][0] == start[1][0] and start[2][0] == start[3][0]
    assert all(
        x[:2] == [0, 0] and x[2:] == y[2:] for x, y in zip(start[0][0], start[2][0], strict=True)
    )
    for model, (programs, codes) in zip(arms, start, strict=True):
        before = model.probabilities()
        model.feedback(codes, [p[3] / 6 for p in programs], 1)
        changed = [
            not np.allclose(a, b) for a, b in zip(before, model.probabilities(), strict=True)
        ]
        assert any(changed) == model.learn
    heldout = league.challenges(CONFIG, "evaluation")
    assert {c["start"] for c in heldout} == {1, 3, 5, 7}
    for k in ["qualification", "selection"]:
        assert {c["start"] for c in league.challenges(CONFIG, k)} <= {0, 2, 4, 6}
    challenges = league.challenges(CONFIG, "training", seed=913, epoch=0)
    assert len(challenges) == CONFIG["training"]["matches"]
    for a, b, c in challenges:
        assert a == dict(start=0)
        assert b["start"] % 2 == c["start"] % 2 == 0


@pytest.mark.skipif(not REFERENCE.exists(), reason="Load gear CAD")
def test_repeated_cuts_keep_mounts_and_renew_only_lost_bonds():
    study = beam.recover()
    mask = bushing_mask(study)
    start = 0
    for part in (study.mesh.driver, study.mesh.follower):
        choices, rejected = carve.catalog(part)
        assert len(choices) == 44
        assert len(choices) + len(rejected) == len(carve.PLAN)
        assert choices[0].part is part
        degree = np.bincount(part.bonds.flatten())
        fixed = mask[start : start + len(degree)]
        start += len(degree)
        for move in choices.values():
            kept = move.retained
            new = move.part.atoms
            edges = move.part.bonds
            n = len(kept)
            after = np.bincount(edges.flatten())
            assert np.array_equal(after[:n], degree[kept]) and np.all(after[n:] == 1)
            assert np.array_equal(new.xyz[:n], part.atoms.xyz[kept])
            assert move.checks["deleted_carbons"] % part.teeth == 0
            assert move.fixed(fixed).sum() == fixed.sum()
            assert len(set(move.removed).intersection(kept)) == 0
            assert len(kept) + len(move.removed) == len(degree)
            sparse = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(new), len(new)))
            assert connected_components(sparse, directed=False, return_labels=False) == 1
            if len(move.caps):
                assert np.all(new.numbers[n:] == 1)
                assert np.allclose(
                    np.linalg.norm(new.xyz[n:] - part.atoms.xyz[move.caps[:, 0]], axis=1),
                    carve.LENGTH,
                )
                assert move.checks["min_new_hh"] >= 1.57
                assert move.checks["min_new_nonbond_hc"] >= 1.8
                assert move.checks["center_change_angstrom"] <= 0.05
