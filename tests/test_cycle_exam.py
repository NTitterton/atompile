"""The benchmark exposes only the 96 public sets of inputs before submission."""

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import cycle_exam as exam
from nanollm.gears.cycle_game import ProposalSet
from nanollm.gears.screen import COLUMNS


def test_export_and_replay(tmp_path, monkeypatch):
    rows = exam.questions()
    dest = tmp_path / "q.jsonl"
    exam.export(dest)
    assert [json.loads(line) for line in dest.read_bytes().splitlines()] == rows
    with pytest.raises(FileExistsError):
        exam.export(dest)
    panel = json.loads(Path("reports/shortlist.json").read_bytes())["requests"]
    assert len(rows) == 96
    assert Counter(q["mesh"] for q in rows) == {"H16-S16": 32, "S8-H16": 32, "S16-S32": 32}
    for row, q in zip(rows, panel, strict=True):
        assert set(row) == {"id", "prompt", "mesh", "load_pn_nm", "pitch_ps", "proposals"}
        assert row["id"] == q["id"]
        assert list(ProposalSet.from_row(row).codes) == q["moves"]
        assert row["mesh"] == q["brief"]["mesh"]
        for a in row["proposals"]:
            assert set(a) == {"rank", "code", "logp", "short"}
            assert set(a["short"]) == set(COLUMNS)
    assert sum(p["code"].startswith("0") for r in rows for p in r["proposals"]) == 164
    for policy in exam.POLICIES:
        role = {"first": "v1.rank1", "linear": "v1.learned"}.get(policy, "v1." + policy)
        key = {q["id"]: q["choices"][role] for q in panel}
        a = exam.controls(policy, rows)
        assert a == key
        out = tmp_path / (policy + ".json")
        exam.save(a, out)
        assert exam.parse(out.read_bytes(), rows) == key
        with pytest.raises(FileExistsError):
            exam.save(a, out)
    monkeypatch.setattr(exam, "MENUS", tmp_path / "changed.gz")
    exam.MENUS.write_bytes(gzip.compress(dest.read_bytes()[:-1]))
    with pytest.raises(ValueError, match="Unexpected benchmark"):
        exam.questions()


def test_choice_formats_and_rejections():
    rows = exam.questions()
    codes = exam.controls("first", rows)
    code = next(k for k, c in codes.items() if c[0] == "0")
    raw = {k: dict(code=c, probabilities=[0.2] * 5) for k, c in codes.items()}
    assert exam.parse(json.dumps(raw), rows) == codes
    for value in (
        None,
        int(codes[code]),
        "999",
        {},
        dict(code=codes[code], probabilities=[0.1] * 5),
        dict(code=codes[code], probabilities=[0.0, 0.3, 0.3, 0.1, 0.3]),
        dict(code=codes[code], probabilities=[False, 0.25, 0.25, 0.25, 0.25]),
    ):
        with pytest.raises(ValueError):
            exam.parse(json.dumps({**codes, code: value}), rows)
    for value in (dict(extra="", **codes), {k: v for k, v in codes.items() if k != code}, []):
        with pytest.raises(ValueError, match="entry per request"):
            exam.parse(json.dumps(value), rows)
    repeated = json.dumps(codes)[:-1] + ', "' + code + '": "' + codes[code] + '"}'
    with pytest.raises(ValueError, match="Duplicate"):
        exam.parse(repeated, rows)


def test_stratified_draws_keep_four_requests_per_cell():
    rows = exam.questions()
    sample = exam.draws(rows)
    assert sample.shape == (8192, 96)
    labels = np.array([str((r["mesh"], r["load_pn_nm"], r["pitch_ps"])) for r in rows])
    for i in (0, 1, 2, 399, 8191):
        assert Counter(labels[sample[i]]) == Counter(labels)
    with pytest.raises(ValueError):
        exam.draws(rows[1:])


def test_question_command_works_outside_checkout(tmp_path, monkeypatch):
    from nanollm import cli

    monkeypatch.chdir(tmp_path)
    p = cli.parser()
    cli.run(p.parse_args(["cycles", "export", "inputs.jsonl"]))
    cli.run(p.parse_args(["cycles", "choose", "answers.json", "--policy", "league"]))
    rows = list(map(json.loads, Path("inputs.jsonl").read_bytes().splitlines()))
    selected = exam.parse(Path("answers.json").read_bytes(), rows)
    assert selected[rows[0]["id"]] == "402"
    assert len(rows) == len(selected) == 96


def test_training_game_included_but_outside_exam():
    from nanollm.gears.cycle_game import Competition

    sample = exam.example()
    assert len(sample["motions"]) == 20
    q = sample["episode"]
    assert q["id"] not in {row["id"] for row in exam.questions()}
    (reward, _), _ = Competition([q]).match(0, 0, 1)
    assert reward == pytest.approx(0.08180, abs=1e-5)


def test_public_cycle_states_and_choices(monkeypatch, tmp_path):
    from nanollm.gears import cycle_picker as picker

    rows = exam.questions()
    states = exam.observations(rows)
    published = json.loads(Path("reports/cycle-inputs.json").read_bytes())
    assert published["splits"]["test"]["sha256"] == states.sha256
    assert states.hidden.shape == (96, 2880)
    with pytest.raises(ValueError, match="order"):
        exam.observations(rows[::-1])

    def blank(branch):
        return picker.CyclePicker(
            branch,
            {
                k: np.ones(v) if k.endswith(".scale") else np.zeros(v)
                for k, v in picker.shapes(branch).items()
            },
        )

    assert exam.learned(blank("joint"), rows) == exam.controls("first", rows)
    monkeypatch.setattr(exam, "STATES", tmp_path / "bad")
    exam.STATES.write_bytes(b"corrupt")
    assert exam.learned(blank("screen"), rows) == exam.controls("first", rows)
    with pytest.raises(ValueError, match="Unexpected prompt"):
        exam.learned(blank("joint"), rows)
