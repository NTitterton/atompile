"""Exercise each Parquet schema and the full scoring interface without new test loads."""

from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import exchange_archive as a

d = a.db


class Tables:
    def __init__(self, root):
        self.root = root

    def add(self, key, split, tab):
        target = self.root / (key + "-" + split)
        pq.write_table(tab, target, compression="zstd")
        assert pq.read_table(target, use_threads=False).equals(tab)

    def batches(self, key, split):
        return pq.read_table(self.root / (key + "-" + split), use_threads=False).to_batches(
            max_chunksize=2
        )


def demo(i, empty=False):
    branch = "fixed" if i % 2 == 0 else "updated"
    uid = f"{branch}.240317.{i:04d}"
    ids = [10, 11, 30 + i]
    key = a.g.c.stamp(ids)
    parent = dict(
        id=uid,
        branch=branch,
        seed=240317,
        body_carbons=ids,
        counts=[9, 10, 12],
        pair_mDa=1000,
        carbon_sha256=key,
        available=3,
        spring_A2=3.25,
    )
    raw = [
        [-1, [2, 3], 15, 200, 1, 21],
        [-1, [3, 4], 40, 140, 5, 7],
        [1, [10, 11], 60, 211, -5, 22],
    ]
    chains = sorted(raw, key=lambda c: d.api.order(key, *c[:2]))
    u, v, w = [chains.index(t) for t in raw]
    r = dict(
        id=uid,
        parent=key,
        screen="BBT" if empty else "B++",
        chains=[] if empty else chains,
        pairs=[] if empty else [[u, w], [v, w]],
    )
    z = np.full((0 if empty else 2, 16), 2000 + i, dtype=np.int64)
    details = None
    if not empty:
        z[0, 0] = -100
        z[1, 9] = -500
        details = dict(
            id=uid,
            moves=2,
            parent=key,
            failed=[],
            raw=a.hashlib.sha256(z.astype("<i8").tobytes()).hexdigest(),
        )
    entry = dict(
        id=uid, parent=key, details_json=None if empty else a.api.canonical(details).decode()
    )
    return r, a.game(parent, r, "test"), entry, z


@pytest.fixture
def exercise(tmp_path, monkeypatch):
    db = Tables(tmp_path)
    monkeypatch.setitem(d.SIZES, "test", 3)
    all_rows, parents, notes, matrices = zip(demo(0), demo(2, True), demo(1), strict=True)
    active = [all_rows[0], all_rows[2]]
    y = [matrices[0], matrices[2]]
    rng = np.random.default_rng(1)
    raw = {
        v: {p: rng.normal(size=(2, d.c.width(p, 3))).astype("f").tolist() for p in d.c.PLAYERS}
        for v in d.t.VIEWS
    }
    note, attacks = d.c.from_training(raw, active, active, y)
    db.add("games", "test", pa.Table.from_pylist(parents, schema=a.GAMES))
    db.add("measurements", "test", a.pack_gains(notes, matrices))
    db.add("coefficients", "train", pa.Table.from_pylist([note["linear"]], schema=a.COEFFICIENTS))
    db.add("decisions", "test", a.decisions(all_rows, note, raw))
    return db, parents, active, y, note, attacks, raw


def test_readback(exercise):
    db, parents, active, y, note, attacks, raw = exercise
    cases, info, again, _ = d.recover(parents, d.rows(db, "decisions", "test"), d.coefficients(db))
    assert info == note and again == raw and [v for _, v in cases] == active
    actual = d.grade(db)
    assert actual == d.results.report(cases, y, parents, note["answers"], attacks)
    assert actual["available"] == 2 and actual["skipped"] == [parents[1]["id"]]
    assert actual["trades"] == 4
    assert [r for r, _, _ in d.measured(db, "test")] == list(parents)
    assert not (db.root / "games-train").exists()


@pytest.mark.parametrize(
    "what", ["wrong", "skipped", "order", "controls", "missing", "attack", "extra"]
)
def test_corruption(exercise, what):
    db, parents, *_ = exercise
    records = list(d.rows(db, "decisions", "test"))
    first = records[0]["submissions"]
    if what == "wrong":
        first[0]["action"] = 1 - first[0]["action"]
    elif what == "skipped":
        records[1]["submissions"] = deepcopy(first)
    elif what == "order":
        first.reverse()
    elif what == "controls":
        first[-1]["scores"] = []
    elif what == "missing":
        first.pop()
    elif what == "attack":
        first[10]["action"] = 9
    elif what == "extra":
        records.append(records[0])
    with pytest.raises(ValueError):
        d.recover(parents, records, d.coefficients(db))


@pytest.mark.parametrize(
    "what", ["body", "tag", "name", "prompt", "pairs", "site", "origin", "raw"]
)
def test_damage(what):
    _, entry, _, _ = demo(0)
    if what == "body":
        entry["body_carbons"].append(90)
    elif what == "tag":
        entry["carbon_sha256"] = "x"
    elif what == "name":
        entry["id"] = "wrong"
    elif what == "prompt":
        entry["reverse"] = entry["original"]
    elif what == "pairs":
        entry["pairs"].reverse()
    elif what == "site":
        entry["chains"][0]["sites"] = [10, 13]
    elif what == "origin":
        entry["branch"] = "spring"
    elif what == "raw":
        entry["chains"][0]["other"] = 1
    with pytest.raises(ValueError):
        d.validate(entry, "test")


def test_sources():
    assert set(a.sources()) == {
        "open-exchange.json",
        "sectors.json",
        "material-swaps.json",
        "shims.json",
        "sector-menus.json",
        "ranking-menus.json",
        "exchange-parents.json",
        "exchange-train.json",
        "exchange-test.json",
        "exchange-tokens.json",
        "exchange-fit.json",
        "exchange-choices.json",
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
        "results.json",
    }
    assert "Diamond_Machine_Parts.LICENSE" in a.sources()
    assert a.sources()["results.json"] == a.RESULT
    assert a.sources()["open-exchange.json"] == a.g.SPEC
    assert set(a.CHAIN.names) == set(d.FIELDS)


def test_public(release_snapshot):
    if not a.PROOF.exists():
        pytest.skip("Pending full exchange measurements and export")
    note = a.read(a.PROOF)
    folder = release_snapshot(a.NAME)
    db = d.evidence(folder, sha256=note["dataset"])
    grade = d.grade(db)
    assert d.api.fingerprint(grade) == note["result"]
    item = next(d.training(folder, sha256=note["dataset"]))
    assert item.play(0, 0)["designer"] == a.t.game(item.gains)[0, 0]
