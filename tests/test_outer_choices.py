"""Match earlier score pooling exactly, even when probabilities are close."""

import numpy as np
import pytest

from atompile import outer_choices as p
from atompile.fetch import digest


def test_same_physical_actions():
    data = p.d.read(p.p.PRED, digest(p.p.PRED), p.p.LIMIT)
    raw = p.d.read(p.p.RAW, data["archive"], p.decoder.LIMIT, packed=True)
    full = p.decoder.unpack(raw, "test")
    values = {k: full[k] for k in p.PLAYERS}
    prob, agreement = p.decisions(values)
    assert len(prob) == 3 and len(values) == 10
    for variant in p.p.STAGES:
        assert prob[variant] == data["probabilities"]["test"]["designer"][variant]
        assert 0 <= agreement[variant] <= p.p.TEST
    del values["base"]
    with pytest.raises(ValueError):
        p.decisions(values)


def test_cancel_current_control(monkeypatch):
    monkeypatch.setattr(p.p, "TEST", 2)
    rng = np.random.default_rng(320)
    baseline = rng.integers(-5, 5, (2, 32)).astype(np.float32)
    table = {k: baseline.copy() for k in p.PLAYERS}
    for seed in p.p.SEEDS:
        table[f"designer-league-{seed}"][0, 11] += 10
    forecasts, agree = p.decisions(table)
    assert p.decoder.winner(forecasts["league"][0]) == 5
    assert agree["league"] == 2
    assert p.decoder.winner(forecasts["fixed"][0]) == 0
    assert forecasts["supervised"][1] == [p.p.SCALE // 16] * 16


def test_mixed_views_fail():
    drafts = ["X" + "2" * 14 + "Y"] * 480

    def note(i):
        return dict(
            view="masked",
            mode="test",
            protocol=p.o.PIN,
            part=i,
            drafts=p.d.stamp(drafts[:240]),
            tokens=dict(rows=240),
        )

    data = dict(
        protocol=p.o.PIN,
        version=p.o.VERSION,
        groups={"masked": {"test": {str(i): note(i) for i in range(2)}}},
    )
    assert p.inputs(data, "masked", drafts) == [note(0), note(1)]
    data["groups"]["masked"]["test"]["1"]["view"] = "visible"
    with pytest.raises(ValueError):
        p.inputs(data, "masked", drafts)
    with pytest.raises(ValueError):
        p.receipt({}, {}, {}, "a" * 64)


def test_real_ensembles():
    if not p.REPORT.exists():
        pytest.skip("Waiting for the six teams")
    doc = p.locked(digest(p.REPORT))
    assert doc["readouts"] == 307200 and set(doc["choices"]) == set(p.o.POLICIES)
    for k, arr in doc["choices"].items():
        assert len(arr) == 480 and set(arr) <= set(p.d.ACTIONS)
        assert 0 <= doc["unanimous"][k] <= 480
    for k, c in doc["identical"].items():
        assert c == sum(
            a == b
            for a, b in zip(
                doc["choices"]["masked_" + k], doc["choices"]["visible_" + k], strict=True
            )
        )
