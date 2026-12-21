"""The blind 75-choice task must work before there is a table of measurements."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_exam as exam


def test_blind_export_and_choices(tmp_path):
    path = tmp_path / "bench" / "prompts.jsonl"
    exam.export(path)
    with pytest.raises(FileExistsError):
        exam.export(path)
    rows = exam.questions()
    assert len(rows) == len({r["id"] for r in rows}) == 960
    saved = Path("reports/full-states.json")
    assert json.loads(saved.read_bytes())["roles"]["test"]["prompts"]["sha256"] == digest(exam.FILE)
    assert len(exam.tm.cells([r for r in rows if r["cohort"] == "reserved"])) == 24
    exported = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert exported == [dict(id=r["id"], prompt=r["prompt"], codes=list(ta.CODES)) for r in rows]
    example = exam.fixed(rows, "001")
    file = tmp_path / "answers.json"
    exam.save(file, example)
    with pytest.raises(FileExistsError):
        exam.save(file, example)
    assert (exam.parse(file.read_bytes(), rows) == ta.CODES.index("001")).all()
    for code in ("1010", 1, "1", "xxx", None, " 001", False, {}):
        first = rows[0]["id"]
        with pytest.raises(ValueError):
            exam.parse(json.dumps({**example, first: code}), rows)
        with pytest.raises(ValueError):
            exam.fixed(rows, code)
    example.pop(rows[2]["id"])
    with pytest.raises(ValueError):
        exam.parse(json.dumps(example), rows)
    with pytest.raises(ValueError, match="Duplicate"):
        exam.parse('{"a":"000","a":"000"}', rows)


def test_both_panels_and_reward_directions():
    rows = exam.questions()
    n = len(rows)
    values = np.zeros((n, 75, 4))
    selection = np.array([r["cohort"] == "reserved" for r in rows])
    values[selection, 0] = 0.6
    values[~selection, 1] = 0.4
    table = ta.pack(
        "cycles",
        [r["id"] for r in rows],
        delivery=values,
        passed=values > 0,
        motion=np.zeros(values.shape, np.int32),
    )
    measured = exam.game(rows, table)
    begin = np.zeros(n, np.int32)
    end = begin + 1
    cfg = json.loads(Path("configs/full-policy.json").read_bytes())["selection"]
    assert {k: cfg[k] for k in exam.INTERVAL} == exam.INTERVAL
    result = exam.compare(measured, begin, end, interval=dict(exam.INTERVAL, draws=128))
    restricted = result["reserved"]
    assert restricted["matches"]["wins"] == 336
    assert restricted["difference"]["delivery"]["interval"] == pytest.approx([0.6, 0.6])
    assert result["all"]["candidate"]["perfect"] == 336
    assert result["all"]["matches"]["losses"] == 624
    assert result["all"]["difference"]["delivery"]["requests"] < 0
    assert result["all"]["attainable"]["possible"] == 960
    with pytest.raises(ValueError):
        exam.game(rows[::-1], table)
    with pytest.raises(ValueError):
        exam.compare(measured, begin, begin - 1)
