import json

import numpy as np
import pytest

from atompile import sign_review as a
from atompile.fetch import digest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from nanollm.workshop import sign_audit as audit  # noqa: E402

p = a.p


@pytest.mark.parametrize("phase", p.STAGES)
def test_reconstruct_epoch(phase):
    cfg = p.settings()["optimizer"]
    table = a.lessons(p.build()["training"])
    seed = p.SEEDS[0]
    ids = np.array(audit.order(seed, 0, phase), np.int64).reshape(-1)
    rng = np.random.default_rng(814)
    shape = (p.TRAIN, a.COLS)
    z, base, first, initial = rng.normal(size=(4, *shape)).astype(np.float32)
    anchors = None if phase == "supervised" else (first, initial)
    m = []
    g = []
    for pos in range(0, len(ids), p.GROUP):
        r = slice(pos, pos + p.GROUP)
        ref = None if anchors is None else tuple(v[ids[r]] for v in anchors)
        metric, grad = a.replay(table, ids[r], z[r], base[r], cfg, phase, anchors=ref)
        g.append(grad)
        m.append(metric)
    values = (ids, np.vstack(g), np.vstack(m), z, base)
    error, deriv = audit.verify_epoch(values, table, phase, cfg, anchors)
    assert error < 1e-10 and deriv < 1e-9
    values[1][0, 2] += 0.001
    with pytest.raises(ValueError, match="derivative"):
        audit.verify_epoch(values, table, phase, cfg, anchors)


def test_schedule():
    assert sum([6, 4, 4]) * 3 * 352 // 16 == 924
    assert a.COLS == 32
    assert audit.run.WIDTH == 32
    assert len(set(audit.run.ROLES)) == 2


@pytest.mark.skipif(not p.FIT.exists(), reason="Await sign fit")
def test_real_fit():
    v = json.loads(p.FIT.read_bytes())
    assert v["plan"]["protocol"] == p.PIN
    assert v["plan"]["inputs"] == digest(p.PLAN)
    assert v["plan"]["prompts"] == digest(p.TOKENS)
    assert v["audit"] == digest(audit.Path(audit.__file__))
    assert v["steps"] == 924 and v["rows"] == 14784
    assert v["adapters"] == 18 and v["gradient_error"] <= audit.GRAD_TOL
    assert v["error"] <= audit.METRIC_TOL
