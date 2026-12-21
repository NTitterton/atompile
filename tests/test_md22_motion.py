from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atompile import md22_motion as motion
from atompile.fetch import atomic_json, digest
from nanollm.directions import trajectory
from nanollm.local_axes import ACTIONS
from nanollm.posttrain.encode import ACTION_ID
from nanollm.posttrain.encode import ACTIONS as VOCAB


def test_frame_names_not_storage_order():
    names = [["cage_2"], ["cage_0"], ["cage_1"]]
    assert motion.permutation(names, "cage", 3).tolist() == [1, 2, 0]
    for bad in (
        [["cage_2"], ["cage_1"], ["cage_2"]],
        [["cage_0"]],
        [["cage_00"]],
        [["bad_0"]],
        [None],
    ):
        with pytest.raises(ValueError):
            motion.permutation(bad, "cage", 3)


def test_endpoint_rule_is_exact_for_a_harmonic_force():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((6, 4, 3))
    e = 2 * (x * x).sum(axis=(1, 2))
    values = motion.work(x, -4 * x, e)
    assert np.allclose(values["residual_ev"], 0, rtol=0, atol=1e-12)
    signed = motion.summary(values, 0.05)
    assert signed["intervals"] == 5 and signed["sign_correct"] == signed["sign_count"] > 0
    reverse = motion.summary(motion.work(x, 4 * x, e), 0.05)
    assert not reverse["sign_correct"]
    with pytest.raises(ValueError):
        motion.work(x, x[1:], e)
    e[2] = np.inf
    with pytest.raises(ValueError):
        motion.work(x, x, e)


def test_time_blocks_and_site_balance():
    cfg = motion.plan()["direction"]
    z = np.array([6] * 20 + [1] * 16)
    rows = list(motion.sample(np.random.default_rng(cfg["seed"]), z, 5032, cfg))
    assert len(set(rows)) == 512
    for j, part in enumerate(np.array_split(np.arange(5032), 16)):
        frames = {i for k, i, _ in rows if k == j}
        assert len(frames) == 8 and frames.issubset(part)
        for t in frames:
            assert sorted(z[s] for k, i, s in rows if i == t) == [1, 1, 6, 6]


def test_direction_independent_of_force_and_external_rotation():
    rng = np.random.default_rng(8223)
    z = np.array([6, 6, 1, 1, 1])
    x = np.array(
        [[0, 0, 0], [1.45, 0, 0], [-0.2, 1.05, -0.04], [-0.2, 0.52, 1.04], [-0.41, -0.82, 1.2]]
    )
    f = rng.standard_normal((len(z), 3))
    key = dict.fromkeys(motion.IDENTITY, 0)

    def prompt(x, f):
        return motion.direction(key, 2, 0, z, x, f, "M")

    data = prompt(x, f)
    assert prompt(x, -f)["prompt"] == data["prompt"]
    assert prompt(x, -f)["answer"] != data["answer"]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    turned = prompt(x @ q + 5, f @ q)
    assert turned["prompt"] == data["prompt"]
    assert np.allclose(turned["alignment"], data["alignment"])
    assert prompt(x, f * 0.001)["answer"] == data["answer"]
    with pytest.raises(ValueError):
        prompt(x, 0 * f)


def test_block_summary_and_prompt_binding():
    cfg = dict(
        motion.plan()["direction"], blocks_per_source=2, frames_per_block=1, sites_per_element=1
    )
    q = [
        dict(
            id=str(i),
            source="one",
            block=i // 2,
            element="CH"[i % 2],
            alignment=[1, -1, 0, 0, 0, 0],
            answer="A",
        )
        for i in range(4)
    ]
    labels = ["C"] * 4
    directions = {
        role: [
            dict(id=str(i), probability=[int(k == i) for k in range(6)], legal_mass=0.2)
            for i in range(4)
        ]
        for role in motion.LEARNED
    }
    samples = motion.scored(q, labels, directions)
    report = motion.measure(samples, cfg)
    assert report["by_policy"]["away"]["all"]["alignment"] == -1
    assert report["by_policy"]["force"]["all"]["correct"] == 1
    assert report["force_minus"]["placement"]["alignment"]["p95"] == 0
    with pytest.raises(ValueError, match="block"):
        motion.measure(samples[:-1], cfg)
    directions["force"][0]["id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        motion.scored(q, labels, directions)
    directions["force"][0].update(id="0", probability=[0.01] * 6)
    with pytest.raises(ValueError, match="conditional"):
        motion.scored(q, labels, directions)


def test_blind_file_has_no_labels(tmp_path, monkeypatch):
    cfg = motion.plan()
    cfg["direction"].update(blocks_per_source=1, frames_per_block=1, sites_per_element=1)
    monkeypatch.setattr(motion, "plan", lambda: cfg)
    rows = [dict(prompt=x, id=motion.tasks.fingerprint(x)) for x in "abcd"]
    path = tmp_path / "prompts.json"
    atomic_json(path, dict(plan=digest(motion.PLAN), prompts=rows))
    assert len(trajectory.questions(tmp_path)) == 4
    rows[1]["answer"] = "C"
    atomic_json(path, dict(plan=digest(motion.PLAN), prompts=rows))
    with pytest.raises(ValueError, match="prompt"):
        trajectory.questions(tmp_path)


def test_batched_readout_uses_last_real_token_and_restores_order():
    rows = [
        SimpleNamespace(actions=ACTIONS, prompt=s, id=s) for s in ("13", "4", "5555", "111", "2")
    ]

    def logits(t):
        logits = torch.zeros((len(t), len(VOCAB)))
        for j, num in enumerate(t):
            logits[j, ACTION_ID[ACTIONS[int(num)]]] = 7.0
        return logits, torch.zeros(len(t))

    decoder = SimpleNamespace(logits=logits)
    basic = SimpleNamespace(hidden=lambda x: x, projection=SimpleNamespace(weight=torch.zeros(1)))
    model = SimpleNamespace(
        model=basic,
        codec=SimpleNamespace(prompt=lambda x: list(map(int, x)), pad=0),
        decoder=decoder,
    )
    outputs = trajectory.scores(model, rows, 8)
    assert [a["id"] for a in outputs] == [r.id for r in rows]
    assert [np.argmax(a["probability"]) for a in outputs] == [3, 4, 5, 1, 2]
    assert all(0 < a["legal_mass"] < 1 for a in outputs)
