"""Independent, wider minibatches and corrupted training receipts."""

import json

import numpy as np
import pytest

from atompile import support_policy as s
from atompile.fetch import digest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import support_audit as audit

p = s.p


@pytest.mark.parametrize("phase", p.STAGES)
@pytest.mark.parametrize("n", [16, 176, 2048])
def test_replay(phase, n):
    rng = np.random.default_rng(814)
    cfg = p.settings()["optimizer"]
    bank = s.Bank(rng.normal(size=(n, 4)), rng.normal(size=(n, 4, 4)))
    z, base, teacher, canonical = rng.normal(size=(4, n, 20)).astype(np.float32)
    batches = p.order(n, p.SEEDS[0], 3, phase)
    anchors = None if phase == "supervised" else (teacher, canonical)
    metrics = []
    grad = []
    for i, ids in enumerate(batches):
        piece = slice(p.BATCH * i, p.BATCH * (i + 1))
        ref = None if anchors is None else tuple(x[ids] for x in anchors)
        a, b = s.replay(bank, ids, z[piece], base[piece], cfg, phase, anchors=ref)
        metrics.append(a)
        grad.append(b.astype(np.float32))
    values = np.array(batches).flatten(), np.vstack(grad), np.vstack(metrics), z, base
    delta, err = audit.verify_epoch(values, bank, phase, cfg, anchors)
    assert delta < 1e-12 and err <= audit.GRAD_TOL
    values[1][-1, -1] += 0.0002
    with pytest.raises(ValueError, match="derivative"):
        audit.verify_epoch(values, bank, phase, cfg, anchors)
    values[0][-1] = values[0][0]
    with pytest.raises(ValueError, match="Unaligned"):
        audit.verify_epoch(values, bank, phase, cfg, anchors)


def test_budgets():
    max_contexts = p.CAPS["train"] * 2 * len(p.SHIFTS)
    steps = 3 * 3 * 4 * max_contexts // p.BATCH
    assert steps == 4608
    assert len(s.LOSS) == 10
    raw = steps * p.BATCH * 2 * s.COLS * 4
    history = steps * (p.BATCH * s.COLS * 4 + p.BATCH * len(s.LOSS) * 8 + p.BATCH * 8 + 8)
    adapter = 18 * audit.run.fit.PARAMETERS * 4
    results = (9 + 1) * max_contexts * s.COLS * 4
    assert raw + 200000 < audit.run.RAW_BYTES
    assert adapter + history + results + 1000000 < audit.run.FIT_BYTES


@pytest.mark.skipif(not p.FIT.exists(), reason="Await support fit")
def test_run():
    v = json.loads(p.FIT.read_bytes())
    plan = v["plan"]
    assert plan["protocol"] == p.PIN
    assert plan["inputs"] == digest(p.QUESTIONS)
    assert plan["training"] == digest(p.TRAINING)
    assert plan["prompts"] == digest(p.TOKENS)
    assert plan["source"] == audit.run.source()
    assert plan["metrics"] == list(s.LOSS)
    assert v["audit"] == digest(audit.Path(audit.__file__))
    assert v["rows"] == 36 * plan["contexts"] == p.BATCH * v["steps"]
    assert v["adapters"] == 18
    assert v["gradient_error"] <= audit.GRAD_TOL
    assert v["error"] <= audit.METRIC_TOL
