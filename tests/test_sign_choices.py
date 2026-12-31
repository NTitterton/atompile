from copy import deepcopy

import numpy as np
import pytest

from atompile import sign_choices as c
from atompile.fetch import digest


def archive(bias=0.0):
    raw = {}
    for i, n in enumerate(c.CONTEXTS):
        data = {k: np.zeros((n, 16), np.float32) for k in c.order(False)}
        for phase in c.p.STAGES:
            for seed in c.p.SEEDS:
                data[f"forecast-{phase}-{seed}"][:, 1::2] = bias
                for v in range(4):
                    data[f"inspector-{phase}-{seed}"][v::4, 2 * ((8 - 2 * v) % 8) + 1] = bias
        raw[str(i)] = c.pack(data, i)
    return raw


def test_predict_when_delta_zero():
    board = c.p.build()
    pred, probe, fore, _, _ = c.forecasts(board, archive())
    np.testing.assert_allclose(pred["soft-band"], pred["league"])
    np.testing.assert_allclose(pred["base"], 0.5)
    np.testing.assert_allclose(probe["league"], 1 / 8)
    assert fore["base"].shape == (196, 4, 8)
    assert len(pred) == 17 and len(probe) == 12
    assert c.TOTAL == 238336


def test_probes_follow_the_physical_sign():
    board = c.p.build()
    raw = archive(3.0)
    pred, probe, _, _, _ = c.forecasts(board, raw)
    m, _ = c.rules.readouts(board["evaluation"])
    np.testing.assert_allclose(pred["fixed"], c.rules.bernoulli(m + 3))
    np.testing.assert_allclose(probe["league"][:, 0], np.exp(3) / (7 + np.exp(3)))
    np.testing.assert_allclose(probe["league"][:, 1:], 1 / (7 + np.exp(3)))
    summary = c.summary(board, raw)
    assert max(summary["mean_range"].values()) == 0
    assert max(summary["mean_inspection_range"].values()) == 0
    assert len(c.p.encode(summary)) < 3_000_000
    board["evaluation"][0]["targets"] = [0] * 8
    with pytest.raises(ValueError):
        c.forecasts(board, raw)


def test_order_and_width():
    assert c.order(False) == c.order(True)[::-1]
    assert len(set(c.order(True))) == 19
    with pytest.raises(ValueError):
        c.unpack({"0": {}})
    raw = archive()
    raw["1"].pop("base")
    with pytest.raises(ValueError):
        c.unpack(raw)
    bad = {k: np.zeros((384, 16), np.float32) for k in c.order(False)}
    bad["base"][0, 0] = np.inf
    with pytest.raises(ValueError):
        c.pack(bad, 0)


def test_changed_context_or_order():
    job = {"test": True}
    raw = archive()
    prompts = {"groups": {"test": {"0": {"n": 384}, "1": {"n": 400}}}}
    runs = [
        [
            dict(
                part=i,
                case="test",
                job=job,
                order=c.order(False),
                scores=c.stamp(raw[str(i)]),
                tensor="0" * 64,
                prefix=dict(plan=prompts["groups"]["test"][str(i)], sha256="1" * 64),
            )
            for i in range(2)
        ]
    ]
    runs.append([dict(deepcopy(row), order=c.order(True)) for row in runs[0][::-1]])
    c.validate_runs(job, runs, raw, prompts)
    runs[-1][0]["prefix"]["sha256"] = "2" * 64
    with pytest.raises(ValueError):
        c.validate_runs(job, runs, raw, prompts)
    with pytest.raises(ValueError):
        c.validate_runs(job, runs[:1], raw, prompts)


@pytest.mark.skipif(not c.p.PRED.exists(), reason="Await prediction traversals")
def test_saved_predictions():
    board, raw = c.verify(digest(c.p.PLAN), digest(c.p.PRED))
    assert len(board["evaluation"]) == 196
    assert len(c.unpack(raw)) == 19
