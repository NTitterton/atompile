"""Round-trip the actual training example, including all seven carbon lattices."""

from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import sector_answers as a
from nanollm.workshop import sector_archive as data

table = data.table


@pytest.fixture(scope="module")
def example():
    source = a.menus("train")[0]
    q = a.evaluate(source)
    return data.game_row("train", source, q), q


@pytest.fixture(scope="module")
def rotors():
    return data.archive.rotors().slice(0, 3).to_pylist()


def test_roundtrip(example, tmp_path):
    r, q = example
    for name, t in [
        ("games", pa.Table.from_pylist([r], schema=data.GAMES)),
        (
            "measurements",
            pa.Table.from_pylist(
                [
                    dict(id=r["id"], choice=c, **s)
                    for c, s in zip(("parent", *data.game.LETTERS), q["points"], strict=True)
                ],
                schema=data.MEASUREMENTS,
            ),
        ),
    ]:
        p = tmp_path / (name + ".parquet")
        pq.write_table(t, p, compression="zstd")
        t2 = pq.read_table(p, use_threads=False)
        assert t.equals(t2)
        items = t2.to_pylist()
        if name == "games":
            assert items[0] == r
            table.validate(items[0], "train")
        else:
            assert [u["choice"] for u in items] == ["parent", *data.game.LETTERS]
            assert [{k: v for k, v in u.items() if k not in ("id", "choice")} for u in items] == q[
                "points"
            ]


def test_seven(example, rotors):
    r, _ = example
    stock = table.Stock.restore(rotors)
    for key in (None, *data.game.LETTERS):
        variant = stock.rebuild(r, key)
        ids = table.apply(r, key)
        other = a.c.stock()[1].build(np.array(ids))
        assert np.allclose(variant.part.atoms.xyz, other.part.atoms.xyz, rtol=0, atol=1e-11)
        assert np.array_equal(variant.part.bonds, other.part.bonds)
        assert np.array_equal(variant.caps, other.caps)
    with pytest.raises(ValueError, match="composition"):
        stock.rebuild(dict(r, counts=[1, 0, 1]), "A")
    with pytest.raises(ValueError, match="letter"):
        stock.rebuild(r, "AA")
    with pytest.raises(ValueError, match="stock"):
        table.Stock.restore(rotors[1:])
    with pytest.raises(ValueError, match="reference"):
        table.Stock.restore(rotors[:2] + [dict(rotors[2], tooth_mask=1)])


@pytest.mark.parametrize(
    "field", ["split", "name", "carbon", "first", "overlap", "edited", "prompt", "bit", "score"]
)
def test_tamper(example, field):
    r = deepcopy(example[0])
    if field == "split":
        r["split"] = "test"
    if field == "name":
        r["id"] = "updated.240319.0000"
    if field == "carbon":
        r["body_carbons"].reverse()
    if field == "first":
        r["options"][0]["fill"] = []
    if field == "overlap":
        r["options"][1]["remove"] = r["options"][1]["fill"]
    if field == "edited":
        r["options"][5]["carbon_sha256"] = "1" * 64
    if field == "prompt":
        r["prompt"] += "?"
    if field == "bit":
        r["passed"][5][1] ^= 1
    if field == "score":
        r["score"][2] += 1
    with pytest.raises(ValueError):
        table.validate(r, "train")


def test_decisions(monkeypatch, example):
    r = example[0]
    results = data.results
    choices = {"controls": {k: [3] for k in results.RULES}}
    for mode in data.game.MODES:
        scores, actions = {}, {}
        for k in results.PLAYERS:
            scores[k] = [[0.0] * (14 if k == "base" else 8 if k.endswith("-tester") else 6)]
            actions[k] = [0]
        choices[mode] = dict(logits=scores, choices=actions)
    t = data.decisions([r], choices)
    assert len(t) == 31
    out = t.to_pylist()
    assert out[0]["physical"] == 0 and out[18]["physical"] == 3
    assert out[18]["carbon_sha256"] == r["options"][3]["carbon_sha256"]
    monkeypatch.setattr(table, "games", lambda *_: iter([r]))
    monkeypatch.setattr(table, "rows", lambda *_: iter(out))
    assert table.decision_rows(None) == choices
    out[18]["physical"] = 0
    with pytest.raises(ValueError, match="physical"):
        table.decision_rows(None)


def test_counts():
    assert table.COUNTS["games"] == dict(train=996, test=440)
    assert table.COUNTS["decisions"] == dict(test=13640)
    assert table.COUNTS["measurements"] == dict(train=6972, test=3080)
    assert table.COUNTS["rotors"] == dict(geometry=3)
    with pytest.raises(ValueError, match="digest"):
        table.evidence(sha256="bad")
