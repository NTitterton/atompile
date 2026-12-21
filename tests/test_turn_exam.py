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


@pytest.mark.parametrize("name", list(exam.models.POLICIES))
def test_exported_geometry_models_choose_the_registered_actions(name):
    import csv
    import gzip

    stage, objective = name.split("-")
    key = "geometry." + objective
    study = "coordinates" if objective in ("sft", "league", "direct") else "stress"
    prefix = f"{study}-{stage}"
    location = Path("reports")
    log = json.loads((location / (prefix + "-export.json")).read_bytes())
    assert log["policies"][key]["sha256"] == exam.models.POLICIES[name]
    assert log["predictions"] == digest(location / (prefix + ".json"))
    with gzip.open(location / (prefix + "-choices.csv.gz"), "rt") as f:
        saved = {r["id"]: r[key] for r in csv.DictReader(f) if r["role"] == "test"}
    rows = exam.questions()
    assert exam.models.decisions(rows, name) == saved
    q = rows[412]
    result = exam.models.design(q["prompt"], name, 75)
    ranked = result["ranked"]
    assert result["id"] == q["id"] and result["mesh"] == q["mesh"]
    assert ranked[0]["code"] == saved[q["id"]]
    assert sorted(m["code"] for m in ranked) == list(ta.CODES)
    assert sum(m["probability"] for m in ranked) == pytest.approx(1)
    p = exam.parse_request(q["prompt"])
    for m in ranked:
        i = ta.CODES.index(m["code"])
        observed = (m["span_angstrom"], m["axial_angstrom"], m["tooth_offset"])
        assert np.allclose(observed, p.poses[i])


def test_design_cli_and_bad_choices(tmp_path, capsys):
    import argparse

    parser = argparse.ArgumentParser()
    exam.configure(parser)
    out = tmp_path / "decisions.json"
    text = exam.questions()[415]["prompt"]
    source = tmp_path / "brief.txt"
    source.write_text(text + "\n", encoding="utf8")
    for opts in (["--index", "416"], ["--prompt", str(source)]):
        exam.run(parser.parse_args(["design", "--policy", "short-sft", "--json", *opts]))
        assert json.loads(capsys.readouterr().out) == exam.models.design(text, "short-sft")
    with pytest.raises(SystemExit):
        parser.parse_args(["choose", str(out), "--policy", "short-league", "--code", "002"])
    with pytest.raises(ValueError):
        exam.models.decisions([dict(id="bad", prompt=text)], "short-sft")
    with pytest.raises(ValueError):
        exam.models.load("../sensitive")
    for opt in (["--index", "0"], ["--top", "76"], ["--index", "961"]):
        with pytest.raises(ValueError):
            exam.run(parser.parse_args(["design", "--policy", "short-sft", *opt]))
    assert not out.exists()
