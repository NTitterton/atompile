"""Exercise ranking archives without reading a transfer load or new prediction."""

from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import ranking_archive as d

t = d.table
c = t.c


@pytest.fixture(scope="module")
def train():
    row = d.a.menus("train")[0]
    sample = d.a.inputs.read(d.a.measurements("train"))[0]
    return row, sample


@pytest.fixture(scope="module")
def menus():
    return d.k.q.read(d.k.OFFERS)[:3]


def fake(menu):
    pts = []
    checks = {k: 0.0 for k in (x.name for x in d.sa.CHECKS)}
    checks["min_pivot"] = 1.0
    for i, source in enumerate([menu, *menu["options"]]):
        pts.append(
            dict(
                carbon_sha256=source["carbon_sha256"],
                hub=4,
                rim=[3] * 16,
                direct=menu["counts"][2],
                second=1,
                stiffness_A2=[1.0 + i / 100] * 16,
                checks=checks,
            )
        )
    return dict(id=menu["id"], points=pts)


def test_tables(train, menus, tmp_path):
    assert t.COUNTS["games"] == dict(train=996, test=335)
    assert t.COUNTS["decisions"]["test"] == 15075
    assert sum(sum(r.values()) for r in t.COUNTS.values()) == 25728
    for split, record, sample in (("train", *train), ("test", menus[0], fake(menus[0]))):
        for name, kind, tab in d.blocks([record], [sample], split):
            assert kind == split
            dst = tmp_path / (split + "-" + name + ".parquet")
            pq.write_table(tab, dst, compression="zstd")
            restored = pq.read_table(dst, use_threads=False)
            assert restored.equals(tab)
            entries = restored.to_pylist()
            if name == "games":
                assert d.recover(entries[0]) == record
                obs, passed = t.validate(entries[0], split)
                assert passed.shape == (6, 8)
                for view in c.rank.VIEWS:
                    for text, j in t.prompts(entries[0], view):
                        assert text == c.rank.prompt(obs, j, view)
            else:
                assert len(entries) == 7
                assert [q["choice"] for q in entries] == ["parent", *c.game.LETTERS]
                for row, expected in zip(entries, sample["points"], strict=True):
                    assert row == dict(id=record["id"], choice=row["choice"], **expected)


@pytest.mark.parametrize(
    "field", ["seed", "order", "plain", "ranked", "passed", "branch", "sha", "score", "original"]
)
def test_game_errors(field, menus):
    original = menus[0]
    row = d.info(original, fake(original), "test")
    if field == "seed":
        row["seed"] += 1
    if field == "order":
        row["order"].reverse()
    if field in c.rank.VIEWS:
        row[field][0] += "!"
    if field == "passed":
        row["passed"][1][4] ^= 1
    if field == "branch":
        row["branch"] = "opening"
    if field == "sha":
        row["carbon_sha256"] = "a" * 64
    if field == "score":
        row["score"][3] = 0.0
    if field == "original":
        row["prompt"] += "!"
    with pytest.raises(ValueError):
        t.validate(row, "test")


@pytest.fixture(scope="module")
def logged(menus):
    obs = [c.game.observe(r) for r in menus]
    rng = np.random.default_rng(491)
    raw = {
        v: {
            key: rng.normal(size=(len(obs), *t.dimensions(v, key))).astype("f").tolist()
            for key in c.PLAYERS
        }
        for v in c.VIEWS
    }
    weights = dict(ridge=[0.0] * 26, ordinal=[0.0] * 34)
    doc = dict(
        views={v: c.describe(v, obs, raw[v]) for v in c.VIEWS},
        controls=c.controls(obs, weights),
        duplicates={v: c.duplicates(obs, v) for v in c.VIEWS},
    )
    return weights, doc, raw, d.decisions(menus, doc, raw)


def test_decisions(logged, menus, tmp_path):
    weights, doc, raw, records = logged
    p = tmp_path / "test.parquet"
    pq.write_table(records, p)
    rows = pq.read_table(p, use_threads=False).to_pylist()
    assert len(rows) == 135
    assert sum(len(r["logits"] or []) for r in rows) == 3 * 716
    assert t.decisions(menus, rows, weights) == (doc, raw)
    with pytest.raises(ValueError):
        t.decisions(menus, rows[1:], weights)
    with pytest.raises(ValueError):
        t.decisions(menus, rows[:-1], weights)
    with pytest.raises(ValueError):
        t.decisions(menus, rows + [rows[-1]], weights)


@pytest.mark.parametrize(
    "field", ["rule", "letter", "carbon", "symbol", "missing", "inexact", "tester", "chosen"]
)
def test_changed_decisions(field, logged, menus):
    weights, _, _, records = logged
    rows = records.to_pylist()
    if field == "rule":
        rows[-1]["logits"] = []
    if field == "letter":
        rows[0]["physical"] = 6
    if field == "carbon":
        rows[1]["carbon_sha256"] = None
    if field == "symbol":
        rows[2]["symbol"] = "!"
    if field == "missing":
        rows[13]["logits"].pop()
    if field == "inexact":
        rows[26]["logits"][1] = 0.1
    if field == "tester":
        rows[4]["carbon_sha256"] = "a" * 64
    if field == "chosen":
        i = (rows[0]["physical"] + 1) % 6
        rows[0].update(
            symbol=c.game.LETTERS[i],
            physical=i,
            carbon_sha256=menus[0]["options"][i]["carbon_sha256"],
        )
    with pytest.raises(ValueError):
        t.decisions(menus, rows, weights)


def test_coefficients(train):
    row, sample = train
    entry = d.info(row, sample, "train")
    obs = [c.game.observe(entry)]
    truth = [entry["passed"]]
    fitted = [
        dict(method=m, weights=cls(obs, truth).weights.tolist())
        for m, cls in (("ridge", c.game.Rules), ("ordinal", c.rank.Ordinal))
    ]

    class DB:
        def batches(self, table, split):
            assert (table, split) == ("coefficients", "train")
            return pa.Table.from_pylist(fitted, schema=d.COEFFICIENTS).to_batches()

    assert list(map(len, t.read_coefficients(DB(), [entry]).values())) == [26, 34]
    fitted[0] = deepcopy(fitted[0])
    fitted[0]["weights"][2] += 0.01
    with pytest.raises(ValueError):
        t.read_coefficients(DB(), [entry])
    fitted[0]["weights"].pop()
    with pytest.raises(ValueError):
        t.read_coefficients(DB())
