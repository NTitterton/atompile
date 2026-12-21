"""Blind prompt IDs, source corrections and measured one-shot grading."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli, exam, exposure, grade, tasks
from atompile.fetch import digest
from atompile.release import Package


def test_placement_precision_preserves_the_action_order():
    values = [0.1234567891230002, -0.0, 0.1234567891230002, -0.024, 0.123456789122]
    saved = exam._placement_utilities(values)
    assert saved == [0.123456789123, 0.0, 0.123456789123, -0.024, 0.123456789122]
    assert json.dumps(saved[1]) == "0.0"
    with pytest.raises(ValueError, match="ordering"):
        exam._placement_utilities([0.5, 0.5000000000000001])
    with pytest.raises(ValueError, match="ordering"):
        exam._placement_utilities([1.0, float("nan")])


def save(path, rows):
    with path.open("w") as f:
        for row in rows:
            exam._dump(f, row)
    return path


def tiny(tmp_path, *, bad=False):
    book = Package(tmp_path / "snapshot")
    group = next(
        "composition/C1,H" + str(i)
        for i in range(1, 200)
        if tasks.split_for("composition/C1,H" + str(i)) == "test"
    )

    def add(name, rows):
        path = tmp_path / (name + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows), path)
        book.table(name, "test", path)

    ex = tasks.Example(
        "test", group, "force", "ani2x", "raw", (26,), "A or B?", ("A", "B"), "A", '{"center":2}'
    )
    local = tasks.Example(
        "test",
        group,
        "force_local",
        "other",
        "raw",
        (1,),
        "Direction?",
        tuple("ABCDEF"),
        "C",
        '{"alignment":[0,0,1,-1,0,0]}',
    )
    add("continuation_science", [ex.row()])
    add(
        "ani_force_labels",
        [
            dict(
                collection="continuation_science",
                id=ex.id,
                eligible=True,
                center=2,
                source_row=25 if bad else 26,
                reference_answer="B",
                stored_answer="A",
            )
        ],
    )
    add("force_local", [local.row()])
    for name in grade.PAPERS:
        f = tmp_path / name
        f.write_text("[]")
        book.add(f, "provenance/" + name)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    book.finish(card, "Example", "force_local", {})
    return book.path


@pytest.fixture
def handout(tmp_path):
    source = tiny(tmp_path)
    folder = tmp_path / "exam"
    result = exam.create(
        source,
        folder,
        split="test",
        sections=("science", "local_forces"),
        sha256=digest(source / "manifest.json"),
    )
    return folder, result


def test_held_out_labels_and_standalone_scoring(handout, tmp_path, capsys):
    folder, result = handout
    assert result["questions"] == 2 and result["aligned"] == result["changed"] == 1
    prompts = list(map(json.loads, (folder / "prompts.jsonl").read_text().splitlines()))
    assert all(set(q) == {"id", "choices", "prompt", "task", "section"} for q in prompts)
    assert all(set(q["prompt"][0]) == {"role", "content"} for q in prompts)
    assert [q["id"] for q in prompts] == sorted(
        tasks.fingerprint(t) for t in ("A or B?", "Direction?")
    )
    responses = save(
        tmp_path / "responses",
        [
            dict(id=q["id"], answer=" B\n" if q["section"] == "science" else "D")
            for q in reversed(prompts)
        ],
    )
    args = [str(folder), str(responses), "--sha256", result["sha256"]]
    original = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", str(Path(grade.__file__).resolve()), *args], cwd=tmp_path
        )
    )
    cli.run(cli.parser().parse_args(["score", *args]))
    assert json.loads(capsys.readouterr().out) == original
    assert original["invalid"] == 0 and original["science"]["macro_accuracy"] == 1
    assert original["local_forces"]["alignment"] == -1 and original["local_forces"]["correct"] == 0
    assert "composite" not in original
    with pytest.raises(ValueError, match="SHA-256"):
        grade.score(folder, responses, sha256="bad")


def test_reject_bad_reference_or_training_split(tmp_path):
    source = tiny(tmp_path, bad=True)
    dest = tmp_path / "exam"
    with pytest.raises(ValueError, match="validation or test"):
        exam.create(source, dest, split="train")
    with pytest.raises(ValueError, match="Unmatched"):
        exam.create(source, dest, split="test", sections=["science"])
    assert not dest.exists()
    with pytest.raises(ValueError, match="outside"):
        exam.create(source, source / "oops", split="test", sections=["science"])


@pytest.mark.parametrize("file", grade.OUTPUTS)
def test_protect_each_exam_file(tmp_path, handout, file):
    folder, result = handout
    (folder / file).write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        grade.score(folder, tmp_path / "unused", sha256=result["sha256"])


def test_cannot_omit_hard_prompts(handout, tmp_path):
    folder, _ = handout
    p = tmp_path / "responses"
    rows = [
        dict(id=json.loads(line)["id"], answer=None)
        for line in (folder / "prompts.jsonl").read_text().splitlines()
    ]
    with pytest.raises(ValueError, match="Missing"):
        grade.score(folder, save(p, rows[1:]))
    with pytest.raises(ValueError, match="repeats"):
        grade.score(folder, save(p, rows + rows))
    with pytest.raises(ValueError, match="Unexpected"):
        grade.score(folder, save(p, rows + [dict(id="d" * 64, answer="B")]))
    with pytest.raises(ValueError, match="Duplicate"):
        grade._answers(b'{"id":"1","answer":"A","answer":"B"}')
    score = grade.score(folder, save(p, rows))
    assert score["invalid"] == 2 and score["science"]["macro_accuracy"] == 0
    assert score["local_forces"]["alignment"] == -1


def test_physical_utility_and_equal_weight_by_machine():
    q = dict(section="placement", choices=["001", "100"])
    k = dict(group="A", passes=[1, 3], trials=3, utility=[-0.2, 0.9])
    a = grade._choice(q, k, "100")
    b = grade._choice(q, dict(k, group="B"), None)
    assert grade._choice(q, k, 1)["utility"] == -1.0
    assert grade._choice(q, k, "1")["passes"] == 0
    score = grade._placement([a, a, b])
    assert score["utility"] == pytest.approx(-0.05)
    assert score["all_pass"] == 2 and score["solvable"] == 3
    assert score["passes"] == 6 and score["trials"] == 9
    assert score["uniform_utility"] == pytest.approx(0.35)
    assert score["invalid"] == 1


def test_paired_scoring_holds_the_drive_fixed():
    choices = [f"000 100 204 303 4{i:02d}" for i in range(16)]
    a, b = (dict(section=name, choices=choices) for name in grade.PROGRAMS)
    k = dict(
        group="S16-S8",
        trials=4,
        passes=[4, 1] + [0] * 14,
        utility=[1, 0] + [-1] * 14,
        work=[0.75, 0.2] + [0] * 14,
    )
    h = dict(k, work=[0.25, 0.8] + [0] * 14, passes=[2, 4] + [0] * 14)
    pairs = {"library": {"x": (a, k, choices[0])}, "powered": {"x": (b, h, choices[1])}}
    panel = grade._paired(pairs)
    assert panel["changed"] == 1
    assert panel["fixed_speed_with_motor_answers"]["reversed"]["passes"] == 1
    assert panel["motor_with_fixed_speed_answers"]["reversed"]["target_work"] == 0.25
    pairs["library"]["x"] = (dict(a, choices=choices[::-1]), k, choices[0])
    with pytest.raises(ValueError, match="paired"):
        grade._paired(pairs)


@pytest.mark.parametrize("mutation", ["duplicate", "wrong-menu", "absent", "score", None])
def test_reward_requires_all_four_measurements(monkeypatch, mutation):
    programs = [["000", "100", "204", "303", f"4{i:02}"] for i in range(16)]
    common = dict(window_id="abc", pair="S8-S8")
    prompts = {"a": dict(**common, programs=programs)}
    trials = []
    scores = []
    for i, codes in enumerate(programs):
        candidate = dict(**common, request_id="a", codes=codes, candidate=i)
        scores.append(dict(**candidate, utility=-0.1875, in_library=True))
        for c, v in enumerate((1, 1, 0, -1)):
            trials.append(
                dict(
                    **candidate,
                    challenge=c,
                    utility=v,
                    admissible=c in (0, 1),
                    delivery_fraction=0.8,
                )
            )
    if mutation == "duplicate":
        trials.append(trials[0])
    if mutation == "absent":
        trials.pop()
    if mutation == "score":
        scores[0]["utility"] = 0.3
    if mutation == "wrong-menu":
        trials[0]["codes"] = programs[1]
    monkeypatch.setattr(
        exam,
        "_rows",
        lambda _, name, split: scores if name.endswith("scores") else reversed(trials),
    )
    rows = exam._opportunities(None, "library", "test", prompts)
    if mutation:
        with pytest.raises(ValueError):
            list(rows)
    else:
        [(uid, fields)] = list(rows)
        assert uid == "a" and fields["passes"] == [2] * 16
        assert fields["work"] == [0.4] * 16


def test_check_excludes_evaluation_before_menu():
    check = runpy.run_path("scripts/check_exam.py")["check_text"]
    window = "Mesh order and load\nContact limits"
    choices = [f"101 201 301 401 {500 + i}" for i in range(16)]
    separator = "\nChoose one complete program from this list.\n"
    held = window + "\nThe speed above is a target." + separator + "\n".join(choices)
    other = (
        window + "\nThe driver maintains the requested speed" + separator + "\n".join(choices[::-1])
    )
    ids = {exposure.prompt_key(held)}
    briefs = {exposure.program_key(held, "powered")[0]}
    with pytest.raises(ValueError, match="Evaluation text"):
        check([held], "powered", ids, briefs)
    with pytest.raises(ValueError, match="Evaluation window"):
        check([other], "library", ids, briefs)
    for key in ("machines", "assembly"):
        with pytest.raises(ValueError, match="Evaluation window"):
            check([window], key, ids, briefs)
    check([other.replace("load", "load + 1")], "library", ids, briefs)
