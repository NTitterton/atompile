"""Recovery of scientific evidence, duplicate letters, training joins and raw scores."""

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import rebuild_results
from atompile.fetch import digest
from nanollm.rival import game, league
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_archive as a
from nanollm.workshop import rebuild_inputs as data
from nanollm.workshop import shim_archive as sh


def labels(count):
    return [dict(passed=[0, 1] * 4, work=0.25) for _ in range(count)]


def roundtrip(items, schema):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(items, schema=schema), buf)
    buf.seek(0)
    assert pq.read_table(buf).to_pylist() == items


@pytest.mark.parametrize("error", [0.0, 0.97])
def test_prior_join(monkeypatch, error):
    site = game.Installation(5, error, error, -0.4, 0.3, -0.1)
    o = sh.game_row("train", 132, site, labels(6))
    old = [{}] * 1536
    old[132] = o
    row = data.game_row("train", 4, site, labels(1)[0], labels(7))
    monkeypatch.setattr(r, "SOURCE_IDS", (132,))
    links = a.prior_keys(old, [row])
    assert len(links) == (3 if error else 2)
    assert links[o["id"], o["candidate"][4]] == (row["id"], 0)
    assert links[o["id"], o["candidate"][0]] == (row["id"], 1)
    assert links[o["id"], o["candidate"][3]] == (row["id"], 2 if error else 1)
    roundtrip([row], a.GAMES)
    row["work"][2] = 0.26
    with pytest.raises(ValueError, match="outcomes"):
        a.prior_keys(old, [row])
    row["work"][2] = 0.25
    row["candidate"][2] = 1 if error else 2
    with pytest.raises(ValueError, match="candidate"):
        a.prior_keys(old, [row])
    row["source_id"] = "train.0131"
    with pytest.raises(ValueError, match="Unmatched"):
        a.prior_keys(old, [row])


def test_one_row_per_decision():
    site = game.Installation(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    row = data.game_row("screen", 0, site, labels(1)[0], labels(7))
    z = {}
    for p, s in rebuild_results.KEYS:
        n = 14 if p == "base" else 8 if p == "tester" else 6
        z[rebuild_results.key(p, s)] = [[0.125] * n]
    scores = dict(choices={k: [0] for k in z}, logits=z)
    proposals = dict(observed=scores, swapped=scores, controls={k: [0] for k in data.game.METHODS})
    final = dict(
        installed={k: {p: [0] for p in (*z, *data.game.METHODS)} for k in rebuild_results.MODES}
    )
    rows = list(a.grading.player_rows([row], proposals, final))
    assert len(rows) == 30
    assert sum(row["logits"] is None for row in rows) == 4
    assert sum(row["candidate"] is None for row in rows) == 6
    roundtrip(rows, a.DECISIONS)
    moves = rebuild_results.read_decisions([row], rows)
    assert moves.picks("league").tolist() == [[0], [0], [0]]


def test_population_matches_commitments():
    for split in a.SPLITS:
        paths = list(a.addresses(split))
        assert len(set(paths)) == len(paths) == a.COUNTS["receipts"][split]
        n = sum(r.schedule(k)["launches"] for k in a.SPLITS[split])
        assert n + (a.REUSED if split == "train" else 0) == a.COUNTS["measurements"][split]
    assert set(a.folders("test", r.ROOT)) == set(r.PANELS) - {"train"}
    assert sum(a.COUNTS["measurements"].values()) == 125976
    assert set(a.files()) >= {
        "plan.json",
        "final.json",
        "results.json",
        "shims.json",
        "choices.json",
    }


def test_verify_all_starts_once():
    buf = a.Measurements()
    row = dict(id="screen.0000", candidate=[0, 1, 1, 2, 3, 4, 5])
    for j in range(6):
        for d in a.rows.DRIVES:
            for c in a.shim_game.CASES:
                v = dict(id=row["id"], drive=d, candidate=j, case=c)
                buf.add(v)
    with pytest.raises(ValueError, match="Duplicate"):
        buf.add(v)
    assert len(buf.table([row])) == 48
    with pytest.raises(ValueError, match="Missing"):
        a.Measurements().table([row])
    with pytest.raises(ValueError, match="extra"):
        extra = a.Measurements()
        extra.add(v)
        extra.table([])


def test_no_substitution_of_evidence(tmp_path):
    records = [(k, "site-0000.json.gz", False) for k in a.SPLITS["test"]]
    src = a.folders("test", tmp_path / "src")
    for p, fn, _ in records:
        league.store(src[p] / fn, dict(name=p))
    tab = a.evidence.collect(src, records)
    target = a.folders("test", tmp_path / "target")
    a.evidence.restore(tab, target, records)
    for k, f, _ in records:
        assert digest(src[k] / f) == digest(target[k] / f)
    alt = a.folders("test", tmp_path / "bad")
    v = tab.to_pylist()
    v[0]["file"] = "../train/site-0000.json.gz"
    with pytest.raises(ValueError, match="Unexpected"):
        a.evidence.restore(pa.Table.from_pylist(v, schema=tab.schema), alt, records)
    assert not any(p.exists() for p in alt.values())
    with pytest.raises(ValueError, match="Missing"):
        a.evidence.restore(tab.slice(0, 0), alt, records)
