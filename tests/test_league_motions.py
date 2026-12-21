"""Lock self-play proposals, menu order and physical identities without private data."""

import importlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def league(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("league_motions")


def test_legal_distribution_and_tie_rule(league):
    ids = np.arange(75, 0, -1)
    x = np.full((2, 77), -1e30, dtype=np.float32)
    x[:, ids] = -np.log(75)
    assert league.source.top(x, ids, 5)[0].tolist() == [list(range(5))] * 2
    x[1, 0] = 0
    with pytest.raises(ValueError, match="conditional"):
        league.source.top(x, ids, 5)
    x[1, 0] = -1e30
    x[0, 1] = 0
    with pytest.raises(ValueError, match="conditional"):
        league.source.top(x, ids, 5)


def test_rebuild_full_cycle_self_play_schedule(league):
    reports = Path("reports")
    cfg = league.panel.read(Path("configs/cycle-league.json"))
    data, physics, train = league.source.recover(reports)
    assert league.fingerprint(data) == cfg["training"]["moves"]
    test = league.panel.read(reports / "shortlist.json")
    assert league.fingerprint(test) == cfg["test"]["shortlist"]
    assert len(train) == 4800 and not set(train).intersection(x["id"] for x in test["requests"])
    assert set(data["meshes"]).isdisjoint(x["brief"]["mesh"] for x in test["requests"])
    assert len({(r["brief"].mesh, r["brief"].load, r["brief"].pitch) for r in train.values()}) == 40
    jobs, links = league.schedule(train, physics)
    assert len(jobs) == len({k.token for k in jobs}) == 27724
    assert len(links) == 24000 and sum(map(len, links.values())) == 96000
    assert Counter(k.mesh for k in jobs) == {
        "B8-B8": 4948,
        "P6-P6": 5827,
        "S8-S16": 6467,
        "S16-S16": 5644,
        "S8-S8": 4838,
    }
    assert all(tuple(c) == league.tables.CASES for c in links.values())
    sample = dict(list(train.items())[::41])
    assert league.schedule(sample, physics, league.virtual()) == league.schedule(sample, physics)
    assert all(k.dt == 0.005 for k in jobs)


def test_short_measurements_only_and_no_training_mesh_in_test(league):
    probe = importlib.import_module("league_screen")
    folder = Path("reports")
    _, train, x, meta = probe.train(folder)
    assert (
        league.fingerprint(meta)
        == "bddab8b137d354bdd20010c809bebf3619fcedbbc227b1fea3fdb30c05e6be25"
    )
    assert meta["placements"] == 24000 and meta["short"]["available"] == 947
    assert meta["short"]["v1"] == 722 and meta["short"]["league"] == 947
    _, test, y, cert = probe.testing(folder)
    assert (
        league.fingerprint(cert)
        == "ad080a8223bf85fbad2aa5ad099749eccb45e01e2fa0882b67c6957af07adfae"
    )
    assert len(test) == 96 and set(test).isdisjoint(train)
    assert {r["brief"].mesh for r in test.values()}.isdisjoint(
        r["brief"].mesh for r in train.values()
    )
    for features, records in ((x, train), (y, test)):
        assert list(features) == list(records)
        for key, f in features.items():
            assert list(f) == records[key]["moves"]
            assert all(tuple(row) == probe.screen.COLUMNS for row in f.values())
            assert len(records[key]["logp"]) == 5


def test_covered_episode_is_playable_without_any_private_artifacts(league):
    audit = importlib.import_module("check_league")
    q = league.panel.read(audit.pack.DEMO)
    assert (
        league.fingerprint(q) == "f779fcfdafa4eb2e6a2a17672aefb1c64f74ebfaf39de4cb9ec98cfb87a29ee4"
    )
    row = q["episode"]
    rows = [row]
    assert league.pa.Table.from_pylist(rows, schema=audit.pack.EPISODE).to_pylist() == rows
    assert audit.check_demo(audit.pack.DEMO, Path("reports")) == dict(
        episodes=1, motions=20, grades=20, matches=25
    )
    fixture = audit.game.Competition(rows)
    assert fixture.requests[0].codes == ("121", "111", "241", "120", "221")
    reward, values = fixture.match(0, 0, 1)
    assert reward == pytest.approx([0.08179960869831374, -0.08179960869831374])
    assert values == pytest.approx([0.5040906639766485, 0.340491446580021])
    info = audit.pack.summary(rows)["overall"]
    assert info["first"]["delivery"] == pytest.approx(0.672120885302198)
    assert info["first"]["passed"] == 3
    assert info["available"] == 0 and info["any_delivery"] == 1
    assert all(r["trials"][1]["failed"] == ["support"] for r in row["proposals"])
    records = audit.verify.unique(q["motions"], "token")
    conditions = league.panel.read(league.rt.CFG)
    row["proposals"][0]["trials"][0]["delivery"] = 0.0
    with pytest.raises(ValueError, match="Grade disagrees"):
        audit.regrade(rows, records, conditions)
    row["proposals"][0]["trials"].reverse()
    with pytest.raises(ValueError, match="motion or case"):
        audit.regrade(rows, records, conditions)
