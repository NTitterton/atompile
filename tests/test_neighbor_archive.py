"""Round-trip the ungraded prompts, proposals and complete single-edit neighborhoods."""

import json

import numpy as np
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import neighbor_archive as p

n = p.m
r = n.m


def test_layout():
    assert set(n.PLANS.values()) == set(p.DOCS) | {"rules-" + k for k in p.RULES}
    assert len(p.MODS) == len(set(p.MODS))
    assert len(n.SEATS) == len(set(n.SEATS)) == 48
    assert len(r.RAW) == 25
    assert len([*p.sources()]) == len(n.PLANS) + 3
    assert sum(r.old.raw.width(k.partition("-")[2] or k) for k in r.RAW) == 1272
    for key in ("tooth", "choice", "cut"):
        assert key in p.prior.DECISION.names


def test_tables(tmp_path):
    words = json.loads(n.panel.OLD.read_bytes())["train"]
    table = json.loads(n.panel.TRAINING.read_bytes())["table"]
    a, b, c = [n.s.Outcome(v, 0, "5" * 64) for v in (5, (1 << 127) + 15, 1)]
    games = [n.Game(i, w, tuple([a, b, c] + [a] * 46)) for i, w in enumerate(words)]
    weights = {
        k: [0] * n.panel.model.design(["0" * 16], offsets).shape[1]
        for k, offsets in n.panel.OFFSETS.items()
    }
    trained = dict(rules=n.panel.PIN, coefficient_scale=n.panel.model.SCALE, weights=weights)
    rng = np.random.default_rng(1122)
    scores = {
        case: {
            k: rng.normal(size=(512, r.old.raw.width(k.partition("-")[2] or k)))
            .astype(np.float32)
            .tolist()
            for k in r.RAW
        }
        for case in r.CASES
    }
    picks, policy = r.propose(words, trained, table, scores)
    note = dict(
        picks=picks,
        words=n.g.stamp(words),
        questions=n.N,
        payload=n.g.stamp(scores),
        rules=n.panel.PIN,
    )
    store = p.Package(tmp_path / "data")
    sheets = [
        ("interactions", "fit", n.coefficients(weights["neighbors"]), p.INTERACTION),
        ("requests", "test", (job.task for job in games), p.prior.REQUEST),
        ("trials", "test", p.trials(games), p.prior.TRIAL),
    ]
    for case in r.CASES:
        sheets.append(
            ("decisions", case, p.ballots(games, note, case, scores[case]), p.prior.DECISION)
        )
    for table_name, split, values, schema in sheets:
        p.package.store(store, table_name, split, split, p.g.table(values, schema))
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    store.finish(card, "test", "requests", {})
    db = Snapshot(store.path)
    assert n.local_rule(db) == weights["neighbors"]
    assert n.ask(db, 511) == games[511].task
    assert list(n.games(db)) == games
    accepted = n.submit(db, [0] * 512)
    assert (
        accepted["gain"] == 1536
        and accepted["accepted_new"] == 1536
        and not accepted["accepted_losses"]
    )
    d = dict(plan=dict(drafts=words), choices=note, development=trained, training=dict(table=table))
    raw, recovered = n.recover_scores(db, d)
    assert raw == scores
    for mode in r.CASES:
        assert all(np.array_equal(policy[mode][key], v) for key, v in recovered[mode].items())
    note["picks"]["controls"]["neighbors"][0] = 1
    with pytest.raises(ValueError):
        n.recover_scores(db, d)


@pytest.mark.skipif(not p.PROOF.exists(), reason="Needs the completed Neighbor Repairs release")
def test_released_records():
    d, h, _ = p.plans()
    check = json.loads(p.PROOF.read_bytes())
    assert check["counts"] == p.counts(d)
    assert check["launches"] == 256 * len(d["direct"]["drawings"])
    assert check["direct"] == d["direct"]["results"]["both"]
    assert check["fine"] == d["refined"]["results"]["both"]
    assert all(check[k] == v for k, v in p.details().items())
    with pytest.raises(ValueError):
        n.check(d, {**h, "fit": h["measurements"]})
