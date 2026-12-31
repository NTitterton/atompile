"""The same input prefixes, minibatches, optimizer, and a genuinely different reward."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from nanollm.workshop import protected_fit as job

p = job.p


def test_strict_game():
    # One strict success and one failed edit losing the start under condition 7.
    b = np.zeros((1, 49, 128), dtype=bool)
    b[0, :, 7] = True
    b[0, 1:3, :3] = True
    b[0, 2, 7] = False
    gain, raw = p.labels(b)
    z = torch.zeros(1, 48, dtype=torch.double, requires_grad=True)
    q = torch.zeros(1, 8, dtype=torch.double, requires_grad=True)
    loss = job.run.original.objectives(z, torch.as_tensor(raw), z, q, job.run.enc.settings())
    # Expected value (1 - 0.5 / 8) / 48. The tester should learn condition seven.
    assert loss["reward"].item() == pytest.approx((1 - 0.5 / 8) / 48)
    (loss["loss"] + loss["tester_loss"]).sum().backward()
    assert z.grad[0, 0] < z.grad[0, 2] < z.grad[0, 1]
    assert q.grad.argmin() == 7
    assert gain[0, 0] == 6 and gain[0, 1] == 2


def test_checked_targets():
    if not p.DEV.is_file():
        pytest.skip("Training labels pending")
    doc, labels = p.audit(job.DEV_PIN)
    raw, prior, gain = job.arrays(doc, labels)
    assert raw.shape == (512, 48, 8)
    assert (raw == -4).any()
    z = job.corrected(np.zeros_like(prior, dtype=np.float64), prior)
    metrics = job.metrics(z, raw, prior, gain)
    assert metrics["wins"] == 59 and not metrics["changed"]
    assert metrics["worst_challenge"] < metrics["mean_reward_uniform"]
    labels["reward"][0][0][0] = 5
    with pytest.raises(ValueError):
        job.arrays(doc, labels)
    doc["payload"] = p.g.stamp(labels)
    with pytest.raises(ValueError):
        job.arrays(doc, labels)


def test_compare_receipts():
    if not job.run.FIT.is_file():
        pytest.skip("Requires earlier net gain reference")
    old = json.loads(job.run.FIT.read_bytes())["run"]
    new = copy.deepcopy(old)
    new.update(
        reference_training=old["training"],
        study=p.PIN,
        prior="a" * 64,
        teacher="b" * 64,
        score="c" * 64,
    )
    new["training"] = job.contract(new)
    job.matched(new, old)
    for k in (
        "teacher",
        "prior",
        "score",
        "base",
        "columns",
        "archive",
        "training",
        "earlier",
        "tokens",
    ):
        alt = copy.deepcopy(new)
        alt[k] = "9" * 64
        with pytest.raises(ValueError):
            job.matched(alt, old)
    new["seeds"][str(job.run.SEEDS[0])]["history"]["direct"][1]["tokens"] -= 1
    with pytest.raises(ValueError):
        job.matched(new, old)


def test_fit():
    if not p.FIT.is_file():
        pytest.skip("Awaiting new player")
    note = json.loads(p.FIT.read_bytes())
    old = json.loads(job.run.FIT.read_bytes())["run"]
    job.matched(note["run"], old)
    assert note["version"] == "protected-fit-1"
    assert note["rules"] == p.PIN
    assert note["development"] == job.DEV_PIN
    assert note["prior"] == note["run"]["prior"]
    assert note["teacher"] == note["run"]["teacher"]
    assert note["payoff"] == note["run"]["score"]
    assert note["training_metrics"]["prior"]["wins"] == 59
    assert len(note["checks"]) == 3
    for row in note["checks"].values():
        assert row["games"] == 6144 and row["examples"] == 8192 and row["steps"] == 512
        assert row["max_mean_error"] < 1e-8
