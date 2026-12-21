import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atompile.curriculum import write
from atompile.fetch import atomic_json, digest
from atompile.tasks import brief
from nanollm.posttrain.symmetry import CYCLE, TASKS, challenge, direct, mutations, parts, score


def fixture(task):
    source = dict(atomic_numbers=[6, 1, 1, 8], source="test", object="fixture", source_row=1)
    body = (
        "\nNearest offsets in Å, up to eight within 5 Å"
        "\nH 1.000 0.000 0.000\nH 0.000 2.000 0.000\nO -3.000 0.000 0.000"
    )
    question, choices, answer = {
        "shell": (
            "How many listed sites are within 2.4 Å of C at the origin?",
            ("0", "1", "2", "3", "4", "5 or more"),
            2,
        ),
        "angle": (
            "Which interval contains the angle between the first two neighbors at C?",
            ("<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°"),
            1,
        ),
        "force": ("Force on C?", ("+x", "-x", "+y", "-y", "+z", "-z"), 1),
        "species": ("Identify the masked atom at the origin.", ("N", "H", "C", "Fe"), 2),
    }[task]
    return replace(
        brief(task, source, question + body, choices, answer, target_force_ev_a=[-3.0, 0.2, 0.1]),
        split="test",
    )


def test_equivariance_and_changed_target():
    original = [fixture(task) for task in TASKS]
    assert np.linalg.det(CYCLE) == 1
    assert np.array_equal(CYCLE @ CYCLE @ CYCLE, np.eye(3))
    variants, info = challenge(original)
    assert info["generated"] == 14 and info["removed"] == 0
    for row in variants:
        details = json.loads(row.details)
        parent = fixture(row.task)
        if row.task in ("shell", "angle"):
            assert direct(row) == row.answer
        if details["operation"] == "cycle":
            assert np.array_equal(parts(row)[-1], parts(parent)[-1] @ CYCLE)
            if row.task == "force":
                assert row.answer == "F"
        if details["operation"] == "relabel":
            assert parent.answer != row.answer
            assert (
                parts(row)[3][row.actions.index(row.answer)]
                == parts(parent)[3][parent.actions.index(parent.answer)]
            )
    oracle = {e.id: e.answer for e in original + variants}
    for rows in score(original, variants, oracle).values():
        for op, values in rows.items():
            assert values["both_correct"] == values["correct_given_original"] == 1
            assert values["consistency"] == (None if op == "changed" else 1)
    fixed = score(original, variants, {key: "A" for key in oracle})
    assert fixed["force"]["cycle"]["consistency"] == 0
    assert fixed["angle"]["cycle"]["consistency"] == 1
    assert fixed["species"]["relabel"]["consistency"] == 0
    assert fixed["shell"]["changed"]["moved"] == 0


def test_filter_and_reject_invalid_inputs():
    original = fixture("shell")
    row = next(mutations(original))
    variants, info = challenge([original], [row.id])
    assert row not in variants and info["removed"] == 1
    with pytest.raises(ValueError, match="Repeated parent"):
        challenge([original, original])
    with pytest.raises(ValueError, match="printed numbers"):
        list(mutations(replace(original, answer="F")))
    with pytest.raises(ValueError, match="Rotation"):
        list(mutations(replace(fixture("force"), answer="E")))
    with pytest.raises(ValueError, match="Incompatible"):
        score([original], variants, {e.id: "X" for e in [original, *variants]})


def test_audit_script_integrity(tmp_path):
    import runpy
    from types import SimpleNamespace

    code = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/assess_science.py"))
    test = tmp_path / "extra/test.parquet"
    rows = [fixture(t) for t in TASKS]
    write(rows, test)
    atomic_json(test.with_name("manifest.json"), {"test": {"sha256": digest(test)}})
    plan = SimpleNamespace(args=SimpleNamespace(data=tmp_path), sources=lambda *_: [(test, "test")])
    root = tmp_path / "out"
    original, variants, info, path = code["cases"](plan, root, create=True)
    assert original == rows and info["kept"] == len(variants)
    assert code["cases"](plan, root)[1] == variants
    pred = tmp_path / "moves.json"
    atomic_json(
        pred,
        [
            dict(id=r.id, group=r.group, task=r.task, answer=r.answer, moves=[r.answer])
            for r in original
        ],
    )
    receipt = {"predictions_sha256": digest(pred)}
    assert code["read_moves"](original, receipt, pred) == {r.id: r.answer for r in original}
    pred.write_text("[]")
    with pytest.raises(ValueError, match="Changed original"):
        code["read_moves"](original, receipt, pred)
    write(variants[1:], path)
    with pytest.raises(ValueError, match="Different variant"):
        code["cases"](plan, root)
