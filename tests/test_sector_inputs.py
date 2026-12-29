"""Legal menus, exact composition, source split and exclusion of reverse moves."""

from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import sector_inputs as inp


@pytest.fixture(scope="module")
def task():
    pool, known = inp.inventory()
    first = pool["train"][0]
    return pool, known, inp.menu(first, known)


def test_source(task):
    pool, known, example = task
    assert [len(pool[k]) for k in inp.PARTS] == [996, 440]
    assert {p["branch"] for p in pool["test"]} == {"updated", "fixed"}
    assert len(known) == 1446
    assert example["id"] == "opening.0004"
    assert example["available"] == 848
    assert sum(m["ranked"] for m in example["options"]) == 3
    assert len(example["options"]) == 6
    assert example["options"][0]["features"] == [8, 162, 223, -5, 105, 172, -6, 1157, 38469, 37312]


def test_exact_mass(task):
    pool, known, row = task
    assert row == inp.menu(pool["train"][0], known)
    ids = np.asarray(row["body_carbons"])
    for o in row["options"]:
        m = inp.edit(o)
        assert inp.pair_key(m) == inp.pair_key(m.reversed())
        assert o["carbon_sha256"] not in known
        other, cut = inp.p.realize(ids, m)
        assert inp.c.stamp(other) == o["carbon_sha256"]
        assert inp.p.composition(cut.part) == tuple(row["counts"])
        assert inp.c.mass(cut.part.atoms) + inp.c.mass(inp.c.stock()[0].atoms) == row["pair_mDa"]
        assert o["features"][-1] == o["features"][-2] - o["features"][-3]


def test_blocked_drawing_and_pair(task):
    pool, known, row = task
    ban = inp.pair_key(inp.edit(row["options"][0]).reversed())
    existing = row["options"][1]["carbon_sha256"]
    other = inp.menu(pool["train"][0], known | {existing}, {ban})
    children, used = inp.used([other])
    assert len(used) == len(children) == 6 and ban not in used and existing not in children
    assert other["rejections"]["training exchange"] == 1
    assert other["rejections"]["known drawing"] == 1
    denied = {inp.pair_key(m) for m in inp.p.choices(np.asarray(row["body_carbons"]))}
    blank = inp.menu(pool["train"][0], known, denied)
    assert not blank["options"]
    assert blank["rejections"] == {"training exchange": 848}


def test_small_runner(monkeypatch, task):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import sector_menus as script

    pool, known, row = task
    script.setup(known, set())
    assert script.make(pool["train"][0]) == row
    with pytest.raises(ValueError, match="count"):
        script.report(dict(train=[row], test=[row]))


def test_limit(tmp_path):
    import gzip

    file = tmp_path / "x.gz"
    file.write_bytes(gzip.compress(b"[0]"))
    assert inp.read(file, 100) == [0]
    file.write_bytes(gzip.compress(b"0" * 1000))
    with pytest.raises(ValueError):
        inp.read(file, 100)
    file.write_bytes(gzip.compress(b"[1, 2]"))
    with pytest.raises(ValueError):
        inp.read(file)
