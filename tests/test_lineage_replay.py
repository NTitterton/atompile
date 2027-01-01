"""Replay on published historical inputs, never on uncommitted stiffness or load results."""

import json
from pathlib import Path

import pytest

from atompile import lineage_replay as r
from atompile.fetch import digest

m, v, e = r.m, r.v, r.e


def historical():
    return {
        k: json.loads(Path("reports", m.PLANS[k] + ".json").read_bytes())
        for k in (
            "predictions",
            "fit",
            "prompts",
            "schedules",
            "examples",
            "four",
            "fixture",
            "library",
        )
    }


def test_past_forecasts(monkeypatch):
    d = historical()
    raw = m.c.read_archive(d["predictions"]["archive"])
    # Substitute the first 56 historical cases for a finalist pool and the next eight for controls.
    cases = [
        dict(
            name=f"grown-{i:03d}",
            margin=-i,
            carbon_sha256=row["carbon_sha256"],
            inputs=row["inputs"],
        )
        for i, row in enumerate(d["examples"]["evaluation"][:56])
    ]
    _, indices, controls = m.q.deck(cases, d["examples"]["evaluation"])
    groups = {
        k: {
            a: [x["carbon_sha256"] for x in cases[7 * j : 7 * j + 7]]
            for j, (r0, a) in enumerate(m.BRANCHES)
            if r0 == k
        }
        for k in m.STARTS
    }
    panel = dict(
        search="practice", cases=cases, index=indices, control=controls, groups=groups, sources={}
    )
    tape = m.t.pack({k: a[:256] for k, a in m.c.unpack(raw).items()})
    doc = dict(
        panel=panel,
        reader=v.source(),
        revision="r",
        tokenizer="t",
        microbatch=4,
        final_batch=16,
        tokens={},
    )
    pin = "0" * 64
    runs = [
        dict(
            prefix=dict(plan=m.t.context(pin, doc), sha256="f" * 64, seconds=1),
            order=m.c.order(rev),
            raw=m.t.stamp(tape),
            seconds=2,
        )
        for rev in (False, True)
    ]
    d["questions"] = doc
    d["choices"] = v.receipt(pin, doc, tape, runs)
    h = dict(questions=pin)
    monkeypatch.setattr(
        Path, "read_bytes", lambda _: pytest.fail("Reader requested local receipts")
    )
    result = r.predictions(d, h, raw, tape)
    assert len(list(m.tickets(result))) == 28
    assert result["scores"] == 77824 and result["checked"] == 9728
    assert {k: len(rows) for k, rows in m.forecasts(result)} == dict(
        forecaster=17 * 56, inspector=12 * 56
    )
    d["choices"]["tickets"][e.STARTS[0]]["league"] = "missing"
    with pytest.raises(ValueError):
        r.predictions(d, h, raw, tape)


def test_require():
    with pytest.raises(ValueError):
        r.require({}, {})


@pytest.mark.skipif(not e.RESULT.is_file(), reason="Awaiting published signed trials")
def test_full_plan():
    from nanollm.workshop import lineage_archive as a

    d, h, _ = a.plans()
    r.require(d, h)
    assert h["forces"] == digest(e.RESULT)
    assert r.dimensions(d)["loads"]["test"] == r.overview(d)["signed"]
    h["search"] = "1" * 64
    with pytest.raises(ValueError):
        r.require(d, h)
