"""Compare the masked learning objectives and recover a full paired run from a tiny table."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("placement_study")


def test_soft_ce_and_streaming(study):
    h = torch.randn(4, 5, dtype=torch.float32)
    layer = torch.randn(11, 5)
    tok = torch.tensor([0, 2, 9, 4, 10])
    known = h @ layer.T
    for tile in (1, 3, 8, 12):
        z, m = study.states.partition(h, layer, tok, tile=tile, batch=3)
        y = known[:, [1, 3, 5, 6, 7, 8]]
        torch.testing.assert_close(z, y.logsumexp(-1))
        torch.testing.assert_close(m, y.amax(-1))
    expected = known[:, tok].clone().requires_grad_()
    allowed = torch.tensor([[False, True, False, True, True]] * 4)
    labels = torch.tensor([3, 4, 3, 1])
    target = torch.nn.functional.one_hot(labels, 5).float()
    hard = study.adapter.cross_entropy(expected, z, allowed, labels, 0.32)
    soft = study.soft_loss(expected, z, allowed, target, 0.32)
    torch.testing.assert_close(hard, soft)
    a = torch.autograd.grad(hard.sum(), expected)[0]
    b = torch.autograd.grad(soft.sum(), expected)[0]
    torch.testing.assert_close(a, b)
    legal = expected[:, [1, 3, 4]].logsumexp(-1)
    logmass = legal - known.logsumexp(-1)
    torch.testing.assert_close(-study.invalid_nll(expected, z, allowed), logmass)
    with pytest.raises(ValueError):
        study.states.partition(h, layer, torch.tensor([1, 1]))


def tiny(study):
    torch.manual_seed(1218)
    width = 11
    n = 12
    cfg = json.loads(study.SETTINGS.read_bytes())
    cfg["sft"].update(epochs=2, rank=4, batch=3)
    cfg["rl"].update(epochs=1, batch=4)
    rows = [
        SimpleNamespace(
            task=t,
            actions=("000", "001"),
            answer="000",
            group=t + str(i % 2),
            id=str(i),
            split="train",
        )
        for i, t in enumerate(list(cfg["selection"]) * 4)
    ]
    h = torch.randn((n, width))
    head = SimpleNamespace(base=torch.randn((1026, width)) * 0.002, softcap=0)
    batch = study.learn.Batch(study.adapter.Replay(rows, h, torch.zeros(n), []), head, "cpu")
    batch.max_other = torch.full((n,), -1.0)
    batch.robust = batch.target + 1
    batch.solved = torch.arange(n) < 6
    batch.lengths = torch.arange(10, 10 + n)
    batch.payoffs = torch.full_like(batch.native, -torch.inf)
    i, j = study.ACTION_ID["000"], study.ACTION_ID["001"]
    batch.payoffs[:, i], batch.payoffs[:, j] = -0.1, 0.3
    batch.games = [(np.array([i, j]), np.array([-0.1, 0.3]), np.array([False, True]))] * n
    game = SimpleNamespace(actions=rows[0].actions, robust=np.array([-0.1, 0.3]))
    referee = study.learn.Referee(batch, [game] * n)
    return batch, head, cfg, referee


def test_paired_cohorts_and_frozen_selection(study, tmp_path):
    b, h, c, r = tiny(study)
    pools = {arm: study.cohort(b, arm, c["sft"]) for arm in c["arms"]}
    for tag in ("all", "subset"):
        u, v = pools["nominal_" + tag], pools["robust_" + tag]
        assert torch.equal(u[0], v[0]) and torch.equal(u[1], v[1])
        assert torch.equal(u[2], b.target) and torch.equal(v[2], b.target + 1)
    assert len(u[0]) == 6 and len(pools["soft_all"][0]) == 12
    p = pools["soft_all"][3]
    assert (p[~b.allowed] == 0).all()
    assert torch.allclose(p.sum(-1), torch.ones(len(b)))

    def one(seed, arm="soft_all"):
        return study.train_one(tmp_path, arm, seed, b, b, b, r, h, c, "demo")

    result = one(112)
    assert result == one(112)
    for name in ("nominal_subset", "robust_subset"):
        assert one(112, name)["history"][0]["prompts"] == 6
    history = result["history"]
    assert history[-1]["duels"] == 12 * 16
    assert history[0]["tokens"] == sum(range(10, 22))
    assert result["weights"]["selected"]["summary"] == max(
        history, key=lambda item: item["validation"]["score"]
    )
    with pytest.raises(ValueError, match="Incompatible"):
        study.records(tmp_path, "soft_all", 112, "different")
    path = tmp_path / "soft_all" / "112" / "sft.safetensors"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Changed checkpoint"):
        one(112)


def test_score_weights_geometry_before_requests(study):
    rows = [
        dict(
            group=g,
            task=t,
            utility=u,
            passed=u > 0,
            solvable=True,
            pass_top5=True,
            legal_mass=0.3,
            legal_greedy=False,
        )
        for t, g, u in [("a", "A", 1.0), ("a", "A", 1.0), ("a", "B", -1.0), ("b", "C", 1.0)]
    ]
    m = study.measure(rows, {"a": 0.8, "b": 0.2})
    assert m["score"] == pytest.approx(0.6)
    assert m["tasks"]["a"]["utility"] == 0 and m["tasks"]["a"]["passes"] == 2


def test_contrast_paired_by_seed_and_group(study):
    score = importlib.import_module("placement_score")
    cfg = dict(
        seeds=[1, 2, 3],
        selection=dict(bearing=0.75, drive=0.25),
        bootstrap=dict(seed=720, draws=64, quantiles=[0.05, 0.95]),
    )
    zero = [
        dict(task=t, group=g, id=str(i), passed=False, solvable=True, utility=0.0)
        for i, (t, g) in enumerate(
            [("bearing", "A"), ("bearing", "A"), ("bearing", "B"), ("drive", "D")]
        )
    ]
    other = [dict(row, utility=1.0, passed=True) if i == 2 else row for i, row in enumerate(zero)]
    a, b = [other, zero, other], [zero] * 3
    row = score.contrast(a, b, cfg)
    assert row["seeds"] == pytest.approx([0.1875, 0, 0.1875])
    assert row["delta"] == pytest.approx(0.125)
    assert row["q"] == pytest.approx([0.125, 0.125])
    assert row["tasks"]["bearing"]["gained"] == [1, 0, 1]
    assert score.contrast(b, a, cfg)["delta"] == pytest.approx(-0.125)
    with pytest.raises(ValueError, match="Unmatched"):
        score.contrast(a, [zero, zero[::-1], zero], cfg)


def test_rank_by_validation_mean_and_first_best(study):
    cfg = dict(arms=["a", "b"], seeds=[3, 4, 5])
    runs = [
        dict(arm=k, seed=i, weights=dict(selected=dict(summary=dict(validation=dict(score=z)))))
        for k, x in (("a", [0.8, 0.5, 0.5]), ("b", [0.7, 0.7, 0.7]))
        for i, z in zip(cfg["seeds"], x, strict=True)
    ]
    ranking = study.ranking(runs, cfg)
    assert ranking["winner"] == "b" and ranking["arms"]["b"]["seed"] == 3
    with pytest.raises(ValueError):
        study.ranking(runs[1:], cfg)


def test_registered_training_comparison(study):
    import hashlib

    report = Path("reports/placement-study.json")
    cfg = json.loads(study.SETTINGS.read_bytes())
    d = json.loads(report.read_bytes())
    check = json.loads(Path("reports/placement-replay.json").read_bytes())
    assert check["source"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert d["cfg"] == cfg and d["ranking"]["winner"] == d["export"]["arm"] == "robust_subset"
    assert d["export"] == check["exports"]
    assert len(d["runs"]) == 15
    assert check["totals"] == dict(choices=0, top5=0, legal=0, decisions=46 * 2432)
    assert (
        check["peft"]["decisions"] == 2432
        and check["peft"]["choices"] == 0
        and check["max_mass_error"] == 0
    )
    assert d["totals"]["rl"]["duels"] == 15 * 13008 * 16 * 6
    for name, arms in d["means"].items():
        rows = [r for r in d["runs"] if r["arm"] == name]
        assert [r["seed"] for r in rows] == cfg["seeds"]
        assert all(r["parameters"] == 249984 for r in rows)
        vals = [r["checkpoints"]["selected"]["validation"] for r in rows]
        assert d["ranking"]["arms"][name]["seed"] == cfg["seeds"][int(np.argmax(vals))]
        assert d["ranking"]["arms"][name]["mean"] == pytest.approx(np.mean(vals))
        for r in rows:
            for key in study.SELECTIONS:
                k = r["checkpoints"][key]
                phases = r["epochs"]
                if key == "sft":
                    phases = phases[:6]
                if key == "last":
                    phases = phases[-1:]
                best = max(phases, key=lambda v: v["validation"])
                assert all(k[label] == best[label] for label in ("phase", "epoch", "validation"))
                score = sum(
                    w * (1 + k["test"]["tasks"][t]["utility"]) / 2
                    for t, w in cfg["selection"].items()
                )
                assert score == pytest.approx(k["test"]["score"])
        for stage, item in arms.items():
            assert item["scores"] == [r["checkpoints"][stage]["test"]["score"] for r in rows]
            assert item["mean"] == pytest.approx(np.mean(item["scores"]))
    for key, c in d["contrasts"].items():
        x, y = [
            d["means"][arm][stage]["scores"]
            for arm, stage in (k.split(".") for k in key.split("/"))
        ]
        assert c["seeds"] == pytest.approx(np.asarray(x) - y)
        assert c["delta"] == pytest.approx(np.mean(x) - np.mean(y))
        assert sum(g["requests"] for g in c["groups"]) == 2432
        assert np.isclose(c["delta"], sum(g["weight"] * g["delta"] for g in c["groups"]))
    for field in ("tokens", "prompts", "duels", "updates"):
        for phase in ("sft", "rl"):
            assert (
                sum(v[field] for r in d["runs"] for v in r["epochs"] if v["phase"] == phase)
                == d["totals"][phase][field]
            )
    primary = d["contrasts"]["robust_subset.sft/nominal_subset.sft"]
    assert [primary["tasks"][k]["net"] for k in study.states.PLACEMENTS] == [7.0, 41.0, -34.0]
    assert sum(x > 0 for x in primary["seeds"]) == 2
    assert max(d["contrasts"]["robust_subset.selected/nominal_subset.selected"]["seeds"]) < 0


def test_common_delivery_includes_failures(study):
    panel = importlib.import_module("placement_panel")
    a = dict(admissible=True, delivery_fraction=0.8)
    b = dict(admissible=True, delivery_fraction=0.2)
    q = dict(admissible=False, delivery_fraction=None)
    r = panel.common([(a, b), (a, q), (q, a), (q, q)])
    assert r["both"] == r["neither"] == r["gains"] == r["losses"] == 1
    assert r["shared_left"] - r["shared_right"] == pytest.approx(0.6)
    assert r["difference"] == pytest.approx(0.15)
    assert panel.common([(q, q)])["shared_left"] is None
