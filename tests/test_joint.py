"""Validate joint scores, gradients, live simulations and recoverable training."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch import nn

from atompile.curriculum import write
from nanollm.posttrain import progress
from nanollm.posttrain.adapter import SparseLoRA
from nanollm.posttrain.boundaries import Dataset, prepare
from nanollm.posttrain.decoder import Decoder, LoRAConfig
from nanollm.posttrain.encode import ACTIONS
from nanollm.posttrain.runner import optimize
from nanollm.synthesis import engine, matches, policy, questions, space

CFG = json.loads(Path("configs/synthesis.json").read_bytes())


def test_factorization_and_joint_derivatives():
    torch.manual_seed(7)
    logits = torch.randn(2, len(ACTIONS), requires_grad=True)
    ids = policy.slots("cpu")
    allowed = torch.zeros((2, 5, policy.WIDTH), dtype=torch.bool)
    allowed[:, :, :2] = True
    allowed[0, -1, 1] = False
    scores = policy.log_policy(logits, ids, allowed)
    programs = policy.draw(scores, 750)
    assert programs.shape == (2, 750, 5) and programs[0, :, -1].sum() == 0
    all_moves = torch.cartesian_prod(*[torch.arange(2) for _ in range(5)])[None].expand(2, -1, -1)
    joint = policy.likelihood(scores, all_moves)
    torch.testing.assert_close(joint.exp().sum(1), torch.ones(2))
    frozen = policy.log_policy(torch.randn_like(logits), ids, allowed)
    ref = policy.likelihood(frozen, all_moves)
    kl, entropy = policy.kl_entropy(scores, frozen)
    torch.testing.assert_close(kl, (joint.exp() * (joint - ref)).sum(1))
    torch.testing.assert_close(entropy, -(joint.exp() * joint).sum(1))
    reward = torch.tensor([[2.0, 0.25, -0.1, -1.0], [0.0, 0.2, 0.4, 0.9]])
    moves = programs[:, :4]
    loss, _, _ = policy.league_loss(scores, moves, reward, frozen, CFG["rl"])
    baseline = (reward.sum(1, keepdim=True) - reward) / 3
    separate = -((reward - baseline) * policy.likelihood(scores, moves)).mean(1)
    expected = separate + CFG["rl"]["kl"] * kl - CFG["rl"]["entropy"] * entropy
    g, h = [torch.autograd.grad(x.sum(), logits, retain_graph=True)[0] for x in (loss, expected)]
    torch.testing.assert_close(g, h)
    assert torch.all(g[:, ids[:, 3:]] == 0)
    assert g.norm() > 1e-5


class Toy:
    calls = 0

    def choices(self, _pair):
        return [(0, 1)] * 5

    def build(self, window, program):
        assert len(program) == 5

    def measure(self, job):
        self.calls += 1
        req, program, case, pitches, dt = job
        value = (sum(program) - 2 - (0.3 if "start" in case else 0)) / 4
        return dict(
            utility=value,
            accurate=True,
            status="completed",
            delivery_fraction=0.5,
            admissible=value > 0,
        )


def test_contest_is_pairwise_and_cannot_change(tmp_path):
    from types import SimpleNamespace

    domain = Toy()
    req = SimpleNamespace(request=space.requests(CFG, "play", "S8-S8"))
    with ThreadPoolExecutor(1) as pool:
        arena = matches.Arena(domain, CFG, pool)
        moves = torch.zeros(1, 4, 5, dtype=torch.long)
        other = moves + 1
        stem = tmp_path / "round.json"

        def play(left, right):
            return arena.contest(req, torch.tensor([4]), left, right, 3, stem, "fixed")

        v, w, z = play(moves, other)
        assert domain.calls == 6 and w < z and torch.all(v < 0)
        torch.testing.assert_close(play(moves, other)[0], v)
        assert domain.calls == 6
        with pytest.raises(ValueError, match="Changed"):
            play(other, moves)
        result = json.loads(stem.read_bytes())
        assert len(result["episodes"][0]["attempts"]) == 8
        assert len(result["episodes"][0]["conditions"]) == 3
        result["episodes"][0]["attempts"][1]["utility"] = 1.0
        stem.write_text(json.dumps(result))
        with pytest.raises(ValueError, match="Changed"):
            play(moves, other)


class Codec:
    pad = 0

    @staticmethod
    def prompt(text):
        return [int(x) % 100 for x in text.encode()[:36]] + [len(text) % 100]


def pool(folder, model, role, cfg, domain):
    records = []
    for w in space.windows(cfg, role, "S8-S8")[:6]:
        target = ((0, 1, 0, 1, 1), 0.4) if role == "supervision" else (None, None)
        records.append(
            questions.Observation(
                role, space.Request(w, 6, "delivery"), dict(status="unseated"), *target
            )
        )
    p = folder / f"{role}.parquet"
    write([e.cache_input(domain) for e in records], p)
    prepare(model, 2, 128, p, folder, reserve=0, codec=Codec())
    ds = Dataset.read(
        folder, model.name, 2, 128, p, "validation" if role == "validation" else "train"
    )
    return policy.Batch(ds, records, domain, "cpu")


def test_two_stage_training_and_resume(tmp_path):
    pytest.importorskip("transformers")
    from test_decoder import tiny

    torch.manual_seed(833)
    cfg = copy.deepcopy(CFG)
    for key in ("sft", "rl"):
        cfg[key].update(batch=3, epochs=2)
    model = tiny("gpt-oss")
    model.projection = nn.Linear(48, len(ACTIONS) + 12, bias=False).requires_grad_(False)
    domain = Toy()
    train, play, valid = [
        pool(tmp_path, model, role, cfg, domain) for role in ("supervision", "play", "validation")
    ]
    assert valid.target is None and play.target is None and train.target.shape == (6, 5)
    head = SparseLoRA(48, 8, 0, scale=1.25)
    dec = Decoder(model, LoRAConfig(2, 4, 8), head, torch.arange(len(ACTIONS)))
    with ThreadPoolExecutor(1) as workers:
        arena = matches.Arena(domain, cfg, workers)
        benchmark = matches.Benchmark(arena, valid)
        for phase in ("sft", "rl"):
            folder = tmp_path / phase
            key = progress.initialize(folder, dict(config=cfg, phase=phase))
            trainer = engine.Engine(dec, cfg, phase, train, play, arena, folder, key)
            assert optimize(trainer, valid, benchmark, folder, key, 1, 1) is None
            restored = engine.Engine(dec, cfg, phase, train, play, arena, folder, key)
            result = optimize(restored, valid, benchmark, folder, key, 1)
            assert result["epochs"] == 2 and result["updates"] == 4
            assert result["duels"] == (48 if phase == "rl" else 0)
            if phase == "rl":
                assert len(list((folder / "matches").glob("*.json"))) == 4
            assert result["best"]["validation"]["count"] == 6


def test_assembly_lock_export_and_test_accounting(tmp_path, monkeypatch):
    """Use a tiny native model, full real prompt and checkpoint code and invented dynamics."""
    from types import SimpleNamespace

    from test_decoder import tiny

    from atompile.fetch import atomic_json, digest
    from nanollm.synthesis import final, fit, select, teachers

    class TestDomain(Toy):
        def choices(self, pair):
            return [(0, 1), (0, 1), (4, 5), (3, 4), (0, 1)]

        def build(self, window, program):
            return window, program

        def measure(self, job):
            y = super().measure(job)
            return dict(**y, steps=10, load_work_ev=2.0, positive_work_ev=3.5, delta_energy_ev=-0.5)

    def synthetic(role):
        match = (
            questions.split_requests(cfg, role)
            if role != "supervision"
            else [
                space.Request(w, a, b)
                for w in space.windows(cfg, role, "S8-S8")
                for a in cfg[role]["support"]
                for b in cfg[role]["goals"]
            ]
        )
        return [
            questions.Observation(
                role,
                r,
                dict(status="unseated"),
                *((space.CENTER, 0.1) if role == "supervision" else (None, None)),
            )
            for r in match
        ]

    def measurement(cfg, domain, folder, role, lock=None):
        return questions.read(cfg, domain, folder, role, lock=lock)

    cfg = copy.deepcopy(CFG)
    cfg["training_pairs"] = ["S8-S8"]
    cfg["supervision"]["windows_per_pair"] = 1
    for k in ("validation", "play", "test"):
        cfg[k]["requests_per_pair"] = 3
    for stage in ("sft", "rl"):
        cfg[stage].update(batch=3, epochs=2)
    domain = TestDomain()
    q = tmp_path / "questions"
    q.mkdir()
    plan = SimpleNamespace(name="gpt-oss")
    monkeypatch.setattr(space, "Domain", TestDomain)
    monkeypatch.setattr(fit, "Domain", TestDomain)
    monkeypatch.setattr(teachers, "provenance", lambda _: {"version": "demo"})
    monkeypatch.setattr(
        final,
        "composition",
        lambda w, p: {"mass_da": float(70 - p[0] - p[1]), "atoms": 20 - int(bool(p[0]))},
    )
    monkeypatch.setattr(final, "Encoding", lambda _: SimpleNamespace(render=lambda text: text))

    def create():
        torch.manual_seed(777)
        m = tiny("gpt-oss")
        m.projection = nn.Linear(m.width, len(ACTIONS) + 17, bias=False).requires_grad_(False)
        return m

    def attach(m):
        return Decoder(
            m, LoRAConfig(2, 4, 8), SparseLoRA(48, 8, 0, scale=1.25), torch.arange(len(ACTIONS))
        )

    src = tmp_path / "primary.safetensors"
    attach(create()).checkpoint(src)
    orig = dict(
        model=plan.name,
        revision="demo",
        recommended="self_play",
        alternatives={"self_play": dict(sha256=digest(src))},
    )
    monkeypatch.setattr(fit, "primary", lambda *_: (orig, src))

    def stage_inputs(roles):
        for role in roles:
            path = q / f"{role}.parquet"
            write([x.cache_input(domain) for x in synthetic(role)], path)
            atomic_json(
                q / f"{role}.json",
                dict(
                    sha256=digest(path),
                    settings=teachers.tournament.fingerprint(cfg),
                    role=role,
                    preparation=digest(Path(questions.__file__)),
                    lock=digest(tmp_path / "locked.json") if role == "test" else None,
                    count=len(synthetic(role)),
                ),
            )
            assert measurement(
                cfg, domain, q, role, lock=tmp_path / "locked.json" if role == "test" else None
            )
            prepare(create(), 2, 128, path, tmp_path, reserve=0, codec=Codec())

    def initialize(plan, root, cfg, domain, roles):
        groups = {}
        data = fit.read_sets(root, cfg, domain, roles)
        for (path, split), role in zip(fit.files(root, roles), roles, strict=True):
            ds = Dataset.read(root, plan.name, 2, 128, path, split)
            groups[role] = policy.Batch(ds, data[role], domain, "cpu")
        return attach(create()), groups

    monkeypatch.setattr(fit, "initialize", initialize)
    stage_inputs(questions.ROLES[:-1])
    with pytest.raises(ValueError, match="Lock"):
        select.verify(tmp_path, cfg)
    fit.fit(plan, tmp_path, cfg, 1)
    lock = select.verify(tmp_path, cfg)
    assert lock["contests"]["duels"] == 24
    assert lock["contests"]["evaluations"] == 144
    stage_inputs(["test"])
    dest = tmp_path / "peft"
    report = final.evaluate(plan, tmp_path, cfg, 1, dest)
    assert report["runs"]["attempted"] == 168 and report["runs"]["physical"] <= 168
    assert report["paired"]["reversed"]["self_play_vs_supervised"]["robust"]["n"] == 3
    assert report["results"]["center"]["energy"]["aggregate_delivery"] == 0.5
    assert teachers.load(dest / "assembly.json")["choice"] == lock
    assert final.evaluate(plan, tmp_path, cfg, 1, dest) == report
    record = tmp_path / "test/block-0000.json"
    data = teachers.load(record)
    data["rows"][0]["attempts"][0]["program"][0] = 50
    atomic_json(record, data)
    with pytest.raises(ValueError, match="simulation results"):
        final.evaluate(plan, tmp_path, cfg, 1, dest)
    record = tmp_path / "rl/validation-0.json"
    atomic_json(record, [])
    with pytest.raises(ValueError, match="Modified validation"):
        select.verify(tmp_path, cfg)
