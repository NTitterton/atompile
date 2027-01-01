"""Integrity checks for gradient traces and recorded bridge training."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import bridge_game as a
from atompile.fetch import digest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")
from nanollm.workshop import bridge_audit as audit


@pytest.mark.parametrize("phase", a.STAGES)
def test_altered_history(phase):
    rng = np.random.default_rng(18051)
    seed = a.SEEDS[0]
    prior = rng.integers(-a.UNIT, a.UNIT, (51, 4))
    bank = a.Bank(rng.integers(a.ACTIVE, size=(51, 15)), prior, prior[::-1].copy())
    z, base, frozen = rng.normal(size=(3, a.CONTEXTS, a.WIDTH)).astype(np.float32)
    cfg = a.settings()["optimizer"]
    anchor = None if phase == "supervised" else frozen
    order = a.order(bank, seed, 4, phase)
    args = bank, order, z, base, cfg, phase
    mean, grad = a.replay(*args, anchors=anchor)
    assert audit.check_epoch(*args, anchor, mean, grad) == (0, 0)
    grad[-1, 0] = 1e-15
    with pytest.raises(ValueError, match="gradient"):
        audit.check_epoch(*args, anchor, mean, grad)
    grad[-1, 0] = 0
    grad[0, 1] += 0.0001
    with pytest.raises(ValueError, match="gradient"):
        audit.check_epoch(*args, anchor, mean, grad)
    mean[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        audit.check_epoch(*args, anchor, mean, grad)


def test_bounds():
    run = audit.run
    stages = len(a.SEEDS) * len(a.STAGES)
    steps = stages * a.EPOCHS
    table_bytes = a.CONTEXTS * a.WIDTH * 4
    assert steps == 180
    assert steps * table_bytes + 100000 < run.shared.RAW_BYTES
    size = (steps + stages + 1) * table_bytes + 18 * run.fit.PARAMETERS * 4
    assert size + 2000000 < run.shared.FIT_BYTES
    assert digest(a.CONFIG) == a.PIN
    assert a.WIDTH == 6 and a.CONTEXTS // run.FINAL == 106


@pytest.mark.skipif(not a.FIT.exists(), reason="Await bridge training")
def test_fit():
    receipt = json.loads(a.FIT.read_bytes())
    assert receipt["version"] == "bridge-fit-1"
    assert receipt["adapters"] == 18
    hashes = {receipt["base"]}
    for check in receipt["checks"].values():
        hashes.update(v["result"] for v in check.values())
    assert len(hashes) == 10 and all(len(bytes.fromhex(s)) == 32 for s in hashes)
    assert receipt["updates"] == 180
    assert receipt["error"] <= audit.METRIC_TOL
    assert receipt["gradient_error"] <= audit.GRAD_TOL
    plan = receipt["plan"]
    assert plan["protocol"] == a.PIN
    assert plan["prompts"] == digest(a.TOKENS)
    assert plan["inputs"] == digest(a.DATA)
    assert receipt["examples"] == 180 * (plan["examples"] // 4) * 4
    assert plan["source"] == audit.run.source()
    assert receipt["audit"] == digest(Path(audit.__file__))
    assert all(r["updates"] == 20 for seed in receipt["checks"].values() for r in seed.values())
