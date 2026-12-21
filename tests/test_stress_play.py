"""Check the policy game without reading any experimental results."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
game = pytest.importorskip("nanollm.posttrain.stress_play", exc_type=ModuleNotFoundError)


def trial(n=4):
    cfg = json.loads(Path("configs/stress-play.json").read_bytes())
    cfg["designer"].update(batch=8, epochs=2)
    settings = json.loads(Path("configs/placement-coordinates.json").read_bytes())
    r = torch.Generator().manual_seed(455)
    x = game.cp.Batch(
        torch.randn(16, len(game.features.REQUEST_FEATURES), generator=r),
        torch.randn(16, 75, len(game.features.MOVE_FEATURES), generator=r),
        None,
    )
    y = game.cp.game.Outcomes(np.random.default_rng(22).uniform(size=(16, 75, n)))
    net = game.cp.Network(settings, "geometry", 617)
    return cfg, x, y, net


@pytest.mark.parametrize("n", [4, 36])
def test_match_information_and_repeatability(n):
    cfg, x, y, _ = trial(n)
    indices = torch.tensor([7, 9, 3])
    actions = torch.tensor([[3, 9, 4], [7, 0, 74], [6, 74, 6]])
    credit = torch.from_numpy(y.delivery)
    outcomes = []
    for key in game.ARMS:
        tester = game.Tester(cfg["tester"], key, n, 617)
        contest = game.sample(tester, x, indices, actions, credit, game.streams(cfg, 617))
        assert torch.equal(contest.ordinary, credit[indices[:, None], actions, contest.reference])
        assert torch.equal(contest.challenged, credit[indices[:, None], actions, contest.condition])
        assert torch.equal(contest.advantage, contest.ordinary - contest.challenged)
        assert not contest.reward.requires_grad
        if key == "oracle":
            assert torch.equal(contest.condition, credit[indices[:, None], actions].argmin(-1))
            with pytest.raises(ValueError):
                tester(x, indices, actions)
        else:
            assert torch.allclose(contest.logq.exp(), torch.full((3, 3, n), 1 / n))
            swapped = game.sample(tester, x, indices, actions, 1 - credit, game.streams(cfg, 617))
            assert torch.equal(contest.condition, swapped.condition)
        outcomes.append(contest)
    assert all(torch.equal(t.reference, outcomes[0].reference) for t in outcomes)
    assert all(torch.equal(t.condition, outcomes[0].condition) for t in outcomes[:3])
    assert torch.all(outcomes[-1].reward <= outcomes[0].reward)
    with pytest.raises(ValueError):
        game.sample(tester, x, indices, actions - 1, credit, game.streams(cfg, 617))
    with pytest.raises(ValueError):
        game.sample(tester, x, indices, actions, credit.requires_grad_(), game.streams(cfg, 617))


def test_tester_gradient_prefers_the_worst_condition():
    # Average all 16 independent reference / challenger draws for one move exactly.
    cfg, x, _, _ = trial()
    tester = game.Tester(cfg["tester"], "global", 4, 617)
    q = torch.arange(4).repeat(4)[None, :]
    ref = torch.arange(4).repeat_interleave(4)[None, :]
    y = torch.tensor([0.9, 0.7, 0.0, 0.6])
    p = tester(x, torch.tensor([0]), torch.zeros_like(q))
    contest = game.Contest(torch.zeros_like(q), ref, q, y[ref], y[q], p)
    loss, kl = contest.objective(0.02)
    assert abs(float(kl)) < 1e-6
    loss.backward()
    assert torch.allclose(tester.logits.grad, (y - y.mean()) / 4, atol=1e-7)
    assert tester.logits.grad.argmin() == 2
    with pytest.raises(ValueError):
        game.Contest(q, ref, q, y[ref], y[q], None).objective(0.02)


@pytest.mark.parametrize("arm", game.ARMS)
def test_matched_updates(arm):
    cfg, x, outcomes, net = trial()
    tester = game.Tester(cfg["tester"], arm, 4, 617)
    start = copy.deepcopy(net)
    other = copy.deepcopy(tester)
    history = list(game.train(net, x, outcomes, cfg, 617, tester))
    assert len(history) == 2
    for h in history:
        assert h["updates"] == 2 and h["tester_updates"] == 2 * tester.learned
        assert h["proposals"] == sum(h["conditions"]) == 16 * 16
    assert any(not torch.equal(v, start.state_dict()[k]) for k, v in net.state_dict().items())
    assert tester.learned == any(
        not torch.equal(t, other.state_dict()[k]) for k, t in tester.state_dict().items()
    )
    if arm == "oracle":
        assert all(h["challenged"] <= h["ordinary"] for h in history)
    assert list(game.train(start, x, outcomes, cfg, 617, other)) == history


def test_conditional_failure_measure_includes_unavoidable_cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import stress_choices as choices

    credit = np.zeros((3, 2, 4))
    credit[0] = np.array([0.8, 0.4, 0.3, 0.2])
    credit[1, 1] = [0.25, 0, 0.5, 0.77]
    data = dict(passed=credit > 0, delivery=credit)
    central = np.ones(3, np.int64)
    q = np.full((3, 4), 0.25)
    r = choices.expected(data, central, q)
    assert r["mixed"] == 1 and r["mixed_failure"] == 0.25
    assert r["failure"] == pytest.approx(1.25 / 3)
    assert abs(r["below_uniform"]) < 1e-12
    q[1] = [0, 1, 0, 0]
    assert choices.expected(data, central, q)["mixed_failure"] == 1.0
    assert choices.expected(data, np.zeros(3, np.int64), q)["mixed_failure"] is None
    with pytest.raises(ValueError):
        choices.expected(data, central, q / 2)


def test_registered_short_treatments(monkeypatch):
    import csv
    import gzip
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import stress_results as results

    root = Path("reports")
    cfg, _ = results.fit.settings(SimpleNamespace(reports=root))
    raw = json.loads((root / "stress-short-fits.json").read_bytes())
    assert raw["proposals"] == 14745600 and raw["updates"] == 9600 and raw["tester_updates"] == 4800
    with gzip.open(root / "stress-short-choices.csv.gz", "rt") as f:
        rows = [{"id": r["id"]} for r in csv.DictReader(f) if r["role"] == "test"]
    decisions = results.predictions(root, "short", rows)
    assert (
        len(decisions)
        == len(cfg["designers"]) * len(cfg["opponents"]) * (1 + len(cfg["seeds"]))
        == 32
    )
    assert all(a.shape == (960,) and a.min() >= 0 and a.max() < 75 for a in decisions.values())
    assert results.compare_pairs()[0] == ("spatial.conditional", "spatial.uniform")
    with pytest.raises(ValueError):
        results.predictions(root, "short", rows[:-1])
