"""Portable diagnostic moves, opposite-side training and checks on both exports."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import stress_policy as policy
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_models


def test_trained_testers_have_valid_action_distributions():
    with gzip.open("examples/drive/cycle-questions.jsonl.gz", "rt") as f:
        prompts = [json.loads(next(f))["prompt"] for _ in range(10)]
    for name, sha in turn_models.TESTERS.items():
        stage, mode, arm = name.split("-")
        data = json.loads(Path("reports", f"testers-{stage}.json").read_bytes())
        assert data["reader"] == digest(Path(policy.__file__))
        assert data["script"] == digest(Path("scripts/export_testers.py"))
        assert data["policies"][mode + "." + arm]["sha256"] == sha
        assert data["probabilities"] == 100800 * 4 * policy.SIZES[stage]
        tester = turn_models.tester(name)
        p = tester.predict(prompts, ta.CODES[: len(prompts)])
        assert p.shape == (10, policy.SIZES[stage]) and (p > 0).all()
        np.testing.assert_allclose(p.sum(1), 1, rtol=1e-12)
        if arm == "global":
            np.testing.assert_array_equal(p, np.broadcast_to(p[0], p.shape))
        else:
            assert np.max(np.ptp(p, axis=0)) > 0.005
        with pytest.raises(ValueError):
            tester.predict(prompts, ["922"] * len(prompts))
        with pytest.raises(ValueError):
            tester.predict(prompts, ta.CODES)
    with pytest.raises(ValueError):
        turn_models.tester("short-geometry-oracle")


@pytest.mark.parametrize("size", [4, 36])
def test_simple_ensemble(size, tmp_path):
    data = {"logits": np.zeros((3, size), np.float32)}
    data["logits"][0, 0] = 18.0
    tester = policy.StressPolicy("global", size, data)
    path = tmp_path / "selected.safetensors"
    path.write_bytes(tester.serialize())
    fingerprint = digest(path)
    load = policy.StressPolicy.open
    model = load(path, arm="global", n=size, sha256=fingerprint)
    audit = {
        "request": np.zeros(33, np.float32),
        "proposal": np.zeros(8, np.float32),
        "codes": np.arange(size)[:, None],
        "action_mask": np.ones(size, np.int8),
    }
    p = model.probabilities(audit["request"][None, :], audit["proposal"][None, :])[0]
    assert p[0] == pytest.approx((1 + 2 / size) / 3)
    assert model.act(audit, np.random.default_rng(99)) == np.random.default_rng(99).choice(
        size, p=p
    )
    audit["action_mask"][0] = 0
    with pytest.raises(ValueError):
        model.act(audit, np.random.default_rng(99))
    with pytest.raises(ValueError, match="seed order"):
        load(path, arm="conditional", n=size, sha256=fingerprint)
    with pytest.raises(ValueError, match="digest"):
        load(path, arm="global", n=size, sha256="c" * 64)
    data["logits"][0, 0] = np.nan
    with pytest.raises(ValueError):
        policy.StressPolicy("global", size, data)
    with pytest.raises(ValueError):
        policy.StressPolicy("oracle", size, data)


def test_warm_start_from_supervision(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import fit_stress as train

    for key in turn_models.POLICIES:
        horizon, method = key.split("-")
        if method != "sft":
            continue
        _, arch = train.settings("geometry", "conditional", horizon, True)
        nets = train.restore(arch, horizon)
        packed = train.base.export.combine("geometry", nets)
        assert packed.serialize() == turn_models.load(key).serialize()
        with pytest.raises(ValueError):
            train.settings("spatial", "conditional", horizon, True)
    with pytest.raises(ValueError):
        train.settings("index", "conditional", "short", False)
