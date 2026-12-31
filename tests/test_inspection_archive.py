"""Confirm the published exercise is recoverable from training, geometry and question tables."""

import hashlib
import json

import numpy as np
import pytest

from atombench import transfer
from atompile.snapshot import Snapshot
from nanollm.workshop import inspection_archive as a

m = a.m
SHA = {
    "designer": "87692a77bd2ed5007a04cd2e9b68badfba621dddd1a28aae3709b5429630423b",
    "tester": "1593cec017b2ee851a873caba30f917c39f68f728aacfe2ffd966659eab7227c",
}


def test_sources():
    assert set(m.PLANS.values()) == set(a.DOCS) | {"rules-" + k for k in a.RULES}
    assert len(a.MODS) == len(set(a.MODS)) and len(a.RAW) == 6
    assert len(a.sources()) == len(m.PLANS) + 3
    assert a.p.TRAIN == 2560 and a.p.EVAL == 2048 and a.p.WIDTH == 512
    assert a.c.TOTAL == 7208960


def test_inputs(tmp_path):
    pkg = a.Package(tmp_path / "study")
    words, values = a.p.h.training()
    training = a.g.table(m.training(words, values), a.TRAIN)
    a.package.store(pkg, "training", "train", "train", training)
    panel = json.loads(a.p.PLAN.read_bytes())
    before = a.c.measured(panel, "initial", a.digest(a.p.INIT))[:, 0]
    rows = [[m.s.Outcome(m.s.mask(v > 0), m.s.mask(v == 2), "a" * 64)] for v in before]
    for name, split, table in a.questions(panel["drafts"], rows):
        a.package.store(pkg, name, split, split, table)
    card = tmp_path / "intro.md"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Questions", "questions", {})
    db = Snapshot(pkg.path)
    assert "trials" not in db.counts and "predictions" not in db.counts
    for role, expect in SHA.items():
        body = transfer.lines(list(m.questions(db, role)))
        assert hashlib.sha256(body).hexdigest() == expect
    assert sum(row["passed"] for row in m.observations(db)) == 215818
    assert m.ask(db, 0)["draft"] == m.refine.FIRST[0]
    names, states = m.training_data(db)
    assert np.array_equal(states, values) and list(names) == list(words)
    d = dict(plan=panel, learning=json.loads(a.p.DEV.read_bytes()))
    a.repeat.fit(db, d)
    d["learning"]["states"] = "0" * 64
    with pytest.raises(ValueError):
        a.repeat.controls(words, states, d["learning"])


def test_trajectory_order(tmp_path):
    lab, parts, recipe = a.stock()
    pkg = a.Package(tmp_path / "control")
    for name, table in (("rotors", parts), ("cuts", recipe)):
        a.package.store(pkg, name, "geometry", "geometry", table)
    card = tmp_path / "intro.md"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Original gears", "rotors", {})
    read = m.geometry(Snapshot(pkg.path))
    assert read.driver.signature() == lab.driver.signature()
    first = m.refine.FIRST[0]
    assert read.follower(first).signature() == lab.references[first]
    step = a.direct.m
    _, config = step.identity(False)
    word = config["names"][2]
    raw = step.common.read(step.LAUNCHES, step.common.LIMIT)
    lookup = {tuple(row["key"]): row["records"] for row in raw}
    keys = [(word, k) for j in (3, 12) for k in range(8 * j, 8 * j + 8)]
    records = [[w, k, *(lookup[t, k // 8, w][k % 8] for t in m.refine.PANELS)] for w, k in keys]
    service = json.loads(a.sources()["rules-five-loads.json"].read_bytes())
    rows = list(a.repeat.direct_rows(read, service, keys, records))
    assert a.g.table(iter(rows), a.indexed.LAUNCH).to_pylist() == rows
    assert len(rows) == 32 and sum(x["passed"] for x in rows) == 24
    assert [x["code"] for x in rows[::2]] == [k for _, k in keys]
    gear, _ = a.tooth_patterns.assembly(word)
    assert a.repeat.moment(read.follower(word)) == gear.follower.inertia
    records[0][2]["drive"] = "wrong"
    with pytest.raises(ValueError):
        list(a.repeat.direct_rows(read, service, keys, records))


@pytest.mark.skipif(not a.PROOF.exists(), reason="Wait for the complete inspection archive")
def test_report():
    d, h, _ = a.plans()
    report = json.loads(a.PROOF.read_bytes())
    assert report["counts"] == a.counts(d)
    assert report["launches"] == 12845056
    assert report["scores"] == 7208960 and report["primary"] == d["result"]["primary"]
    assert report["fine"] == 401408 and report["direct"] == d["direct"]["recorded"]
    assert report["references"] == 133 and report["passed"] == d["direct"]["results"]["launched"]
    assert report["disagreements"] == d["direct"]["results"]["disagreements"]
    h["fit"] = "1" * 64
    with pytest.raises(ValueError):
        a.repeat.require(d, h)
