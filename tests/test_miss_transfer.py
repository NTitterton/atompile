"""Validate the replay and the cost join without any unpublished outcomes."""

import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import miss_transfer as t
from atompile.fetch import digest

m, p, q = t.m, t.p, t.q


@pytest.fixture(scope="module")
def old():
    prior, plans = m.locked(q.SCHEDULE)
    d = m.checked(p.PRED, plans["inputs"][str(p.PRED)])
    scores = t.c.unpack(t.c.read_archive(d["archive"]))
    assert set(t.source()) >= set(m.source())
    return prior, d["decisions"], scores


def test_new_reader_same_as_original(old):
    prior, official, data = old
    got = t.decide(prior["evaluation"], data, prior["training"])
    assert all(got[k] == official[k] for k in got)
    assert (
        sum(len(v) * 8 for k in ("probabilities", "inspection") for v in got[k].values()) == 45472
    )


def test_original_logits_and_control_failure(old):
    prior, _, data = old
    rows = prior["evaluation"][:28]
    _, indices, controls = q.deck(rows, prior["evaluation"])
    assert controls == list(range(28, 64))
    slab = {k: v[:256] for k, v in data.items()}
    panel = t.restore(rows, prior, t.unpack(t.pack(slab)), indices, controls, data)
    assert all(v.tobytes() == data[k][:112].tobytes() for k, v in panel.items())
    with pytest.raises(ValueError):
        t.restore(rows, prior, slab, indices[::-1], controls, data)
    with pytest.raises(ValueError):
        t.restore(rows, prior, slab, indices, controls[::-1], data)
    trial = deepcopy(slab)
    trial["base"][-1, 0] += 1
    with pytest.raises(ValueError, match="archived control"):
        t.restore(rows, prior, trial, indices, controls, data)
    trial["base"][0, 0] = np.nan
    with pytest.raises(ValueError):
        t.pack(trial)
    trial["base"] = data["base"][:260]
    with pytest.raises(ValueError):
        t.pack(trial)
    del trial["base"]
    with pytest.raises(ValueError):
        t.pack(trial)


def test_repeated_logits_and_plans(old):
    prior, _, data = old
    rows = prior["evaluation"][:40]
    _, ids, controls = q.deck(rows, prior["evaluation"])
    doc = dict(
        panel=dict(cases=rows, index=ids, control=controls, sources={}),
        revision="r",
        tokenizer="t",
        microbatch=4,
        final_batch=16,
        tokens={},
    )
    pin = "f" * 64
    tape = t.pack({k: v[:256] for k, v in data.items()})
    notes = [
        dict(
            prefix=dict(sha256="0" * 64, seconds=1, plan=t.context(pin, doc)),
            seconds=2,
            order=t.c.order(rev),
            raw=t.stamp(tape),
        )
        for rev in (False, True)
    ]
    d = t.receipt(pin, doc, tape, notes)
    assert d["scores"] == 77824 and d["checked"] == 24 * 19 * 4 * 16
    assert d["cases"] == d["unique"] == 40
    assert len(d["schedule"]["orders"]) == 35 and len(t.p.encode(d)) <= t.LIMIT
    with pytest.raises(ValueError):
        t.receipt(pin, doc, tape, notes[::-1])
    with pytest.raises(ValueError):
        t.receipt(pin, doc, tape, notes[:1])
    damaged = deepcopy(notes)
    damaged[0]["prefix"]["sha256"] = "2" * 64
    with pytest.raises(ValueError):
        t.receipt(pin, doc, tape, damaged)
    with pytest.raises(ValueError):
        t.receipt("1" * 64, doc, tape, notes)
    with pytest.raises(ValueError):
        t.inspect(dict(notes[0], seconds=0.2), pin, doc, False, tape)


def repair_cases():
    # Duplicate historical measurements across three toy cohorts to exercise identity checks.
    old = list(p.read("four-cuts")["results"].values())
    keys = q.STUDIES
    docs = {
        key: dict(
            version=key + "-1",
            protocol="fake",
            states=4,
            repeated=4,
            nominal_pN_nm=1070,
            jobs={},
            drawings={},
            results={},
        )
        for key in keys
    }
    rows = []
    for i, r in enumerate(old[:5]):
        members = {}
        name = f"{i:064x}"
        for k, source in enumerate(keys):
            if k <= i <= k + 2:
                ident = f"{k}-{i}"
                members[source] = dict(paths=[i], name=ident)
                job = dict(carbon_sha256=name, paths=[i])
                docs[source]["jobs"][ident] = job
                docs[source]["drawings"][ident] = dict(job, mass_mDa=r["mass_mDa"])
                docs[source]["results"][ident] = deepcopy(r)
        angles = {k: v["estimate_mdeg"] for k, v in r["directions"].items()}
        rows.append(
            dict(
                name=name,
                carbon_sha256=name,
                membership=members,
                inputs=p.features(r["mass_mDa"], 1070, angles),
                fallback=r["fallback"],
            )
        )
    all_pass = [1.0] * 8
    panel = dict(cases=rows, sources={k: dict(protocol="fake") for k in keys})
    vote = dict(
        forecasts=dict(probabilities={k: [all_pass] * 5 for k in m.FORECASTS}),
        schedule=dict(names=[r["name"] for r in rows], orders={k: [m.ALL] * 5 for k in m.METHODS}),
    )
    return panel, vote, docs


def test_all_memberships_and_contradictions():
    panel, vote, docs = repair_cases()
    answer = t.scores(panel, vote, docs)
    assert len(answer["truth"]) == 5
    assert sum(len(v) for v in answer["groups"].values()) == 9
    assert answer["study"]["resampled"] is None
    assert answer["study"]["effect"]["saved"] == 0
    assert answer["study"]["panels"]["all"]["limits"]["full"] == 40
    assert 0 < answer["brier"]["all"]["league"] <= 1
    key = q.RESTORED
    d = docs[key]
    d["repeated"] -= 1
    with pytest.raises(ValueError):
        t.scores(panel, vote, docs)
    d["repeated"] += 1
    d["drawings"]["0-1"]["paths"] = [2]
    with pytest.raises(ValueError):
        t.scores(panel, vote, docs)
    d["drawings"]["0-1"]["paths"] = [1]
    test = d["results"]["0-1"]
    test["directions"]["04+"]["estimate_mdeg"] += 1
    with pytest.raises(ValueError):
        t.scores(panel, vote, docs)
    panel, vote, docs = repair_cases()
    case = docs[key]["results"]["0-2"]
    item = next(v for v in case["directions"].values() if v["passed"])
    item["passed"] = False
    item["along_mdeg"] = 55.0
    case["successes"] -= 1
    case["passed"] = False
    with pytest.raises(ValueError, match="Contradictory"):
        t.scores(panel, vote, docs)
    del docs[key]
    with pytest.raises(ValueError):
        t.scores(panel, vote, docs)


@pytest.mark.skipif(not t.CHOICES.is_file(), reason="Awaiting signed repair schedules")
def test_frozen_transfer():
    _, vote = t.recover(digest(q.BOARD), digest(t.CHOICES))
    assert vote["scores"] == 77824
    assert vote["cases"] <= 58


@pytest.mark.skipif(not t.RESULT.is_file(), reason="Awaiting complete force panels")
def test_scored_transfer():
    doc = json.loads(t.RESULT.read_bytes())
    assert (
        p.encode(t.grade(doc["questions"], doc["schedules"], doc["loads"])) == t.RESULT.read_bytes()
    )
