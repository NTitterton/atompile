"""Exercise the transfer packet on public starting drawings and synthetic outcomes."""

import json
from pathlib import Path

import pytest

from atombench import files, transfer
from atombench import interiors as t
from atompile import bounded_chains as original
from atompile import bounded_results as old


def test_transfer_forms_are_in_the_same_order_and_show_the_original_fields():
    source = Path("reports/new-wheels.json").read_bytes()
    assert files.digest(source) == t.PLAN
    info = json.loads(source)
    data = Path("reports/new-wheels.json.gz").read_bytes()
    rows = t.inventory(info, data)
    questions = t.prepare(info, data)
    assert [q["id"] for q in questions] == [q["id"] for q in rows]
    assert files.digest(transfer.lines(questions)) == t.PACKET
    assert len(rows) == 96 and sum(len(r["pairs"]) for r in rows) == 1920
    assert "vault.005" not in {r["id"] for r in rows}
    for row, q in zip(rows, questions, strict=True):
        assert set(q) == {"id", "prompt"}
        assert q["id"] not in q["prompt"] and row["parent"] not in q["prompt"]
        assert len(q["prompt"].splitlines()) == len(t.HEAD.splitlines()) + 21
        for chain in row["chains"]:
            n, angle, r, h, bin_ = t.descriptor(chain)
            marker = f" {'+' if chain[0] > 0 else '-'}{n - 2}{angle // 5:02d}{r:03d}{h + 500:03d}{bin_:03d}?"
            assert marker == original.marker(chain)


@pytest.mark.parametrize("choice", [-1, 20, 0.0, None, True, "3", [0], {}])
def test_illegal_moves(choice):
    assert t.normalize({"move": choice}, {"id": "a"}) == {"id": "a", "move": None}


def test_duplicated_ids_and_invalid_lines():
    questions = [{"id": k} for k in "abcdef"]
    raw = b'{"id":"b","move":0}\n{"id":"a","move":19}\n{"id":"b","move":1}\n'
    raw += b'{"id":"c","move":0,"other":1}\n{"id":"e","move":1,"move":3}\n'
    raw += b'not-a-record\n{"id":"z","move":1}\n{"id":"d","move":0}\n'
    line, issues = transfer.decode(raw, questions, 20)
    assert line == [19, None, None, 0, None, None]
    assert issues == dict(
        duplicates=1, invalid=1, missing=2, unreadable_lines=2, unrecognized_ids=1
    )
    with pytest.raises(ValueError):
        transfer.submit(questions, [1] * 5 + [None], 20)
    good = [0, 1, 2, 3, 4, 19]
    assert transfer.decode(transfer.submit(questions, good, 20), questions, 20) == (good, {})


def test_one_choice_across_two_grids_and_all_cases_count():
    rows = [{"id": f"{group}.000"} for group in t.FAMILIES]
    g = [[2000, -2000] + [100] * 18, [0, t.FAILED] + [15000] * 18, [5000] * 20]
    z = {"original": g, "shifted": [r[::-1] for r in g]}
    data = t.evaluate(rows, z, [0, 1, None])
    original_result = data["original"]["all"]
    assert original_result == dict(
        wheels=3,
        valid=2,
        passes=1,
        pass_rate=1 / 3,
        positive=1,
        unresolved=1,
        feasible=3,
        reward=-0.5,
    )
    assert data["shifted"]["spiral"]["reward"] == pytest.approx(100 / 2100)
    assert data["shifted"]["fork"]["reward"] == -1
    assert data["shifted"]["all"]["passes"] == 1 and not data["shifted"]["all"]["unresolved"]
    for v in [t.FAILED, -999999, -2000, 0, 2000, 2345, 2**49]:
        assert t.reward(v) == float(old.reward(v))
    with pytest.raises(ValueError):
        t.evaluate(rows, {"original": g, "shifted": g[:-1]}, [0, 1, 2])
    with pytest.raises(ValueError):
        t.evaluate(rows, z, [0, 1, 20])
