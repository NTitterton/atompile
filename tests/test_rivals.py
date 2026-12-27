"""Live installation learning, observation boundaries and exact restart tests."""

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from nanollm.rival import features as ft
from nanollm.rival import game as g
from nanollm.rival import league
from nanollm.rival import policy as p

SEED = 121376


def test_mounted_errors_consistent_and_distinct():
    s = g.Installation(7, -1.0, 1.0, -1.0, 1.0, 1.0)
    trials = s.trials()
    assert [t["load_pn_nm"] for t in trials] == [650, -650, 650, -650]
    assert [t["cold"] for t in trials] == [False, False, True, True]
    for t in trials:
        assert t["pitch_ps"] == 52 and t["scale"] == 1.01
        assert t["axial_delta"] == 0.92 and t["span_delta"] == -0.23
    _, m = g.placement(g.openings()[1], s)
    assert m.clock == 9
    assert len(set(g.panel("test"))) == 192
    assert not set(g.panel("test")) & set(g.panel("validation"))
    assert g.panel("refine") == g.panel("test")[:24]
    assert g.panel("endurance") == g.panel("test")[:32]
    assert g.offered(SEED, 1) == g.offered(SEED, 1)
    assert g.offered(SEED, 1) != g.offered(SEED, 2)


@pytest.mark.parametrize(
    "bad", [(12, 59, 81, 0, 0), (0, 0, float("nan"), 1, 0), (0, 1, 80, 7, 0), (0, 1, 80, 0, True)]
)
def test_fabrication_bounds(bad):
    with pytest.raises(ValueError):
        g.Build(*bad)


def test_installer_cannot_exceed_tolerances():
    for v in ([8, 0, 0, 0, 0, 0], [0, 0, 1.01, 1, 1, 0], [0, 0, 0, float("inf"), 0, 0]):
        with pytest.raises(ValueError):
            g.Installation(*v)
    with pytest.raises(ValueError):
        ft.action(g.openings()[0], [0, 44, 0, 0, 0], [0, 0])


def test_action_is_an_actual_machine():
    build = g.Build(0, 59, 82.1, -2, 15)
    target = [28, 59, 81.975, -1.25, 0]
    code = ft.encoding(build.program, target)
    assert ft.action(build, code, [0, 0]).program == target
    assert ft.action(build, code, [80, -100]).program == [28, 59, 83.6, -6.9, 0]
    assert g.placement(build, g.Installation(0, 0, 0, 0, 0, 0))[0].follower.key.startswith("H16.")
    assert len({tuple(q) for q in ft.geometry(1)}) == 44
    assert len(ft.design(target)) == 42


def test_real_launch_and_work_cannot_be_relabelled():
    b = g.openings()[1]
    s = g.Installation(1, 0.5, -0.6, -0.25, 0.02, -0.6)
    mode = dict(pitches=1, dt=0.03)
    with ThreadPoolExecutor(max_workers=1) as w:
        r = g.matches(w, [b], [s], mode)[0]
    assert r[0]["status"] == "completed"
    assert [x["clock"] for x in r] == [15] * 4
    sample = g.pack(b, s, r)
    assert g.unpack(sample, mode) == (b, s, r)
    for key in ("span_angstrom", "credit", "load_work_ev", "steps"):
        bad = copy.deepcopy(sample)
        bad["measurements"][0][key] += 1
        with pytest.raises(ValueError):
            g.unpack(bad, mode)


def test_supervised_examples_are_only_prior_training():
    x, y, parts, t = ft.training()
    assert x.shape == (2400, 42) and y.shape == (2400, 4, 22) and parts.shape == (2400, 2)
    assert t.shape == (2400, 5)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert (t >= 0).all() and (t < np.array(p.SIZES)).all()


def test_policy_observation_and_sampling():
    actor, tester = p.initialize(SEED)
    parents = g.openings()
    x = p.tensor([ft.design(b.program) for b in parents])
    y = p.tensor(np.random.default_rng(SEED).normal(size=(len(x), 4, 22)))
    # Permuting the four presented measurements preserves all logits.
    for a, b in zip(actor(x, y), actor(x, y.flip(1)), strict=True):
        torch.testing.assert_close(a, b)
    offers = g.offered(SEED, 0)
    _, _, q = p.choose(tester, parents, offers, SEED, 0)
    assert q.min() >= 0.25 / 32 and q.shape == (6, 32)
    torch.testing.assert_close(q.sum(1), torch.ones(6, dtype=torch.float64))
    assert p.quantiles(p.tensor([[0.3, 0.7]]), np.array([[0, 0.299, 0.3, 0.999]])).tolist() == [
        [0, 0, 1, 1]
    ]
    q0 = p.advice(None, parents, offers)
    assert (q0 == 1 / 32).all()


def test_payoff_and_leave_one_out():
    r = [{"credit": x, "utility": 0.5} for x in (0.3, 0.5, 0.6, 0)]
    assert g.grade(r) == pytest.approx(0.175)
    assert g.grade(r, training=True) == pytest.approx(0.2)
    z = torch.tensor([[1.0, 4.0, 7.0]])
    torch.testing.assert_close(p.advantages(z), torch.tensor([[-4.5, 0, 4.5]]))


def test_checkpoint_validation(tmp_path):
    model, _ = p.initialize(SEED)
    path = tmp_path / "a.npz"
    league.save_checkpoint(path, dict(actor=model), verify=False)
    with torch.no_grad():
        model.prior += 1
    with pytest.raises(ValueError):
        league.save_checkpoint(path, dict(actor=model), verify=True)
    league.load_checkpoint(path, dict(actor=model))
    assert (model.prior == 0).all()
    with pytest.raises(ValueError):
        league.load_checkpoint(path, dict(unknown=model))


def test_train_resume_and_audit_without_simulator(tmp_path, monkeypatch):
    cfg = copy.deepcopy(g.settings())
    cfg["design"]["start"] = cfg["design"]["start"][:3]
    cfg["training"]["rounds"] = 2
    cfg["warm_start"]["epochs"] = 1
    monkeypatch.setattr(g, "settings", lambda: cfg)

    def fail_to_seat(*_):
        return dict(
            status="unseated",
            steps=0,
            reason="test",
            accurate=False,
            admissible=False,
            failed=["unseated"],
            utility=-1.0,
            credit=0.0,
        )

    monkeypatch.setattr(g, "launch", fail_to_seat)
    args = (tmp_path, [SEED], ["direct", "league", "frozen", "local"], 1)
    league.train(*args, limit=1)
    league.train(*args)
    monkeypatch.setattr(g, "launch", lambda *_: pytest.fail("Simulator called during replay"))
    league.train(*args, verify=True)
    league.train(*args, verify=True, portable=True)
    _, path = league.locations(tmp_path, SEED, "league")
    saved = league.restore(path / "round-000.json.gz")
    assert saved["round"]["winners"] == [0, 0, 0]
    assert saved["round"]["tester"]["entropy"] > 0
    with pytest.raises(ValueError):
        league.store(path / "round-000.json.gz", {})
    with pytest.raises(ValueError):
        league.train(*args, portable=True)
