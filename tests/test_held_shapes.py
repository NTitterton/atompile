"""Check matched inputs and reject a guessed offset or a changed pose."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from atompile import held_shapes as a

q = a.q


@pytest.fixture(scope="module")
def old():
    cfg = q.settings()
    base = json.loads(q.BASE.read_bytes())
    drawings, history = q.historical(cfg)
    roles = dict(learned=q.UNIFORM, search=q.INDEXED, league=None, local=None)
    plan = dict(roles=roles, protocol=q.PIN, drawings=drawings, cases=[])
    records = []
    for c in q.grid(roles):
        prior = history[c["drawing"], c["index"], c["sign"]]
        c.update(rigid=prior["record"]["rigid"], source_key=prior["key"])
        plan["cases"].append(c)
        records.append(a.measurement(c, dict(prior, key=c["key"]), base, 0))
    scores = q.summarize(plan, [], history, base)
    report = dict(
        **scores,
        inputs=dict(protocol=q.PIN, plan=q.d.stamp(plan)),
        replayed=0,
        audited=0,
        rechecked=0,
        payload=q.d.stamp([]),
        measured=dict(states=0, states_sha256=q.d.stamp([])),
    )
    task = dict(
        protocol_json=q.SPEC.read_text(),
        base_json=q.BASE.read_text(),
        report_sha256=q.d.stamp(report),
        prior_sha256=a.PRIOR,
        plan_json=a.encode(plan).decode(),
        report_json=a.encode(report).decode(),
    )
    return task, records


def test_counts_and_references(old):
    source, rows = old
    plan, report, base = a.read_task(source)
    assert report["requests"] == 128 and report["reused"] == 128
    assert set(plan["drawings"]) == set(q.REFERENCES)
    assert all(r["offset"] is None and r["source_key"] is not None for r in rows)
    new, known = a.split(plan, base, rows)
    assert not new and len(known) == 128
    assert a.counts(4, 9)["measurements"] == dict(signed=256)
    assert q.summarize(plan, new, known, base)["results"] == report["results"]


@pytest.mark.parametrize("key", ["protocol_json", "base_json", "report_json", "plan_json"])
def test_no_reserialization(old, key):
    row = dict(old[0])
    row[key] += " "
    with pytest.raises(ValueError):
        a.read_task(row)


@pytest.mark.parametrize("key", ["prior_sha256", "report_sha256"])
def test_wrong_digest(old, key):
    with pytest.raises(ValueError):
        a.read_task(dict(old[0], **{key: "f" * 64}))


@pytest.mark.parametrize(
    "key,value",
    [
        ("offset", 0),
        ("key", "0"),
        ("source_key", "000-m-0"),
        ("initial_input_pN_nm", 0.0),
        ("status", "failed"),
        ("load_pN_nm", True),
        ("energy_eV", 0.0),
        ("extra_cc", None),
        ("flags", ["changed"]),
        ("state_sha256", None),
    ],
)
def test_changed_scalar(old, key, value):
    source, rows = old
    plan, _, base = a.read_task(source)
    assert rows[0][key] != value
    test = [dict(rows[0], **{key: value}), *rows[1:]]
    with pytest.raises(ValueError):
        a.split(plan, base, test)


def test_requires_the_matching_earlier_release(old, monkeypatch):
    row = old[1][0]
    monkeypatch.setattr(a, "sequence", lambda db: iter([row]))
    with pytest.raises(ValueError, match="Loaded Mesh"):
        a.endpoint(None, row)
    with pytest.raises(ValueError, match="unmodified"):
        a.endpoint(None, dict(row, turn=1.0))
    with pytest.raises(ValueError, match="no recorded state"):
        a.endpoint(None, dict(row, state_sha256=None))


def test_signed_records_do_not_drop_stops(old):
    source, rows = old
    plan, _, base = a.read_task(source)
    few = rows[:-1]
    wrong = deepcopy(plan)
    wrong["cases"][0]["source_key"] = "000-p-1"
    with pytest.raises(ValueError):
        a.split(wrong, base, rows)
    with pytest.raises(ValueError):
        a.split(plan, base, few)
    with pytest.raises(ValueError):
        a.split(plan, base, rows[::-1])


def test_wrong_part():
    for key in ("missing", "not-a-digest", "x" * 64):
        with pytest.raises(ValueError):
            a.evidence(sha256=key)
