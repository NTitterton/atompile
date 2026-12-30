"""Preserve native row order, base logits and all 128 pass flags in Parquet."""

import json

import numpy as np
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import start_archive as p

m = p.m


def test_reports_and_code():
    assert len(set(p.MODS)) == len(p.MODS)
    assert set(p.DOCS) | {"rules-" + v for v in p.RULES} == set(m.PLANS.values()) | {
        "tooth-motion",
        "motion-proposals",
        "motion-trials",
    }
    assert all(
        k.is_file()
        for k in p.sources().values()
        if not k.stem.startswith("launch-") and k.stem != "motion-trials"
    )
    assert p.g.table([{"steps": 537600}], p.indexed.LAUNCH).to_pylist()[0]["steps"] == 537600
    assert p.g.table((m.launches.key_data(i) for i in range(128)), p.KEY).to_pylist()[
        -1
    ] == m.launches.key_data(127)
    assert len(m.SEATS) == 15 and sum(m.c.raw.width(k) for k in m.c.PLAYERS) == 672


def test_synthetic_games(tmp_path):
    panel = json.loads(p.io.PLAN.read_bytes())
    # No physical labels are needed for this round trip.
    x = m.s.Outcome(5, 1, "0" * 64)
    y = m.s.Outcome((1 << 127) + 15, 5, "1" * 64)
    games = {
        i: m.Game(part, j, m.g.draft(panel, i), tuple([x, y] + [x] * 47))
        for part in m.g.PARTS
        for j, i in enumerate(m.g.panel_ids(part))
    }
    first, second = m.panels(games)
    assert len(first) == 656 and len(second) == 144 and len(first[512]) == 1
    assert len(list(m.history(games, "inputs"))) == 82
    assert sum(map(len, m.history(games, "answers"))) == 6912
    train = dict(**m.training(games), plan="2" * 64, rules="3" * 64)
    rng = np.random.default_rng(129)
    z = {
        k: rng.normal(size=(144, m.c.raw.width(k))).astype(np.float32).tolist() for k in m.c.PLAYERS
    }
    picks, logp = m.c.propose(panel, train, z)
    note = dict(
        picks=picks,
        payload=m.g.stamp(z),
        version="launch-picks-1",
        plan=train["plan"],
        questions=144,
        rules=train["rules"],
    )
    pkg = p.Package(tmp_path / "data")
    for part in m.WITH_CHOICES:
        for name, source, schema in [
            ("requests", p.questions(part, games), p.REQUEST),
            ("trials", p.trials(part, games), p.TRIAL),
            ("decisions", p.ballots(part, games, note, z), p.DECISION),
        ]:
            p.package.store(pkg, name, part, part, p.g.table(source, schema))
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "test", "requests", {})
    db = Snapshot(pkg.path)
    assert m.ask(db, "test", 0) == games[512].task
    assert m.ask(db, "example", 15) == games[655].task
    for part in m.WITH_CHOICES:
        assert list(m.games(db, part)) == [games[i] for i in m.g.panel_ids(part)]
        graded = m.submit(db, [0] * m.GROUPS[part], part)
        assert graded["mean"] == 3 and graded["improved"] == m.GROUPS[part]
    scores, read = m.recover_scores(db, dict(plan=panel, choices=note, inputs=train))
    assert scores == z and all(np.array_equal(read[k], v) for k, v in logp.items())
    with pytest.raises(ValueError):
        m.evidence(pkg.path, sha256=db.sha256)


def test_published_inputs():
    if not p.io.OUT["inputs"].exists():
        pytest.skip("Needs the complete training pass")
    panel, inputs, initial = p.io.archive("inputs", p.digest(p.io.PLAN), None, "check")
    games = {
        i: m.Game(part, j, m.g.draft(panel, i), tuple(initial[i]))
        for part in m.g.PARTS
        for j, i in enumerate(m.g.panel_ids(part))
    }
    assert m.g.stamp(list(m.history(games, "inputs"))) == inputs["payload"]
    assert all(v == inputs[k] for k, v in m.training(games).items())


def test_published_release():
    if not p.PROOF.exists():
        pytest.skip("Needs the final direct measurements and package")
    d, h, _ = p.plans()
    proof = json.loads(p.PROOF.read_bytes())
    assert proof["counts"] == p.counts(d)
    assert proof["launches"] == 256 * len(d["direct"]["drawings"])
    assert proof["primary"] == d["result"]["primary"]
    assert proof["fine"] == d["refined"]["results"]["both"]["paired"]
    assert all(proof[k] == v for k, v in p.details().items())
    with pytest.raises(ValueError):
        m.check(d, dict(h, fit=h["answers"]))
