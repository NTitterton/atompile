"""Reusing a diagnosis after a hold must keep the original test pairing."""

import importlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from nanollm.rival import game, program


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts/workshop").resolve()))
    return importlib.import_module("repeats")


def response(first="005000000000000000", second="005000059000000000", name="x"):
    opening = game.openings()[0]
    machine = opening
    pair = []
    for k, code in enumerate((first, second)):
        move = program.Edit.parse(code)
        next_build = move.apply(machine)
        q = np.zeros((6, 61))
        q[range(6), move.values] = 1.0
        pair.append(
            dict(
                id=name,
                candidate=k + 1,
                policy="sft",
                prompt=",".join(f"{value:.6f}" for value in machine.program),
                code=code,
                probabilities=q.tolist(),
                input_tokens=798 if machine == opening else 825,
                changed=machine != next_build,
                grade=0.0 if next_build == opening else 0.5,
                before=asdict(machine),
                after=asdict(next_build),
            )
        )
        machine = next_build
    scores = [0.0] + [r["grade"] for r in pair]
    choice = int(np.argmax(scores))
    for r in pair:
        r["retained"] = choice == r["candidate"]
    return dict(
        opening=asdict(opening),
        policy="sft",
        id=name,
        scores=scores,
        choice=choice,
        selected=pair[choice - 1]["after"] if choice else asdict(opening),
    ), pair


def test_measure_first_difference_only(audit):
    case, pair = response(second="005000059000001000")
    # Suffix distributions use different contexts after the first different code.
    for turn in pair:
        q = turn["probabilities"][2]
        q[0], q[59] = (0.52, 0.48) if turn["candidate"] == 1 else (0.48, 0.52)
    r = audit.inspect_turns(case, pair)
    assert r["first_difference"] == "follower"
    assert r["max_probability_delta"] == pytest.approx(0.04)
    assert r["different_selection"]


def test_relabel_without_edit(audit):
    r = audit.inspect_turns(*response(second="004000000000000000"))
    assert r["first_difference"] == "fault"
    assert not r["different_build"] and not r["different_selection"]
    assert audit.breakdown([r])["changed_codes"] == 1


def test_slots_and_padded_width(audit):
    a = response(name="a")
    b = response(first="005000059000000000", name="b")
    c = response(name="c")
    d = response(name="d")
    out = audit.repeated([a, b, c, d])
    assert set(out) == {"a", "c", "d"}
    assert out["a"]["neighbor_changed"] and out["a"]["neighbor"] == "b"
    assert not out["c"]["neighbor_changed"] and out["c"]["widths"] == [816, 832]
    with pytest.raises(ValueError):
        audit.repeated([a])


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt", "other"),
        ("input_tokens", 200),
        ("changed", False),
        ("candidate", 1),
        ("policy", "league"),
        ("code", "004000059000000000"),
        ("retained", False),
        ("before", asdict(game.openings()[1])),
        ("after", asdict(game.openings()[0])),
        ("probabilities", [[0.3] * 61] * 6),
    ],
)
def test_detect_bad_pairs(audit, field, value):
    c, pair = response()
    pair[1][field] = value
    with pytest.raises(ValueError):
        audit.inspect_turns(c, pair)


def test_recall_only_affects_selected_repeat(audit):
    names = ("base", "sft", "league")
    chosen = {}
    panel = {}
    ix = range(audit.assess.cfg()["sessions"])
    for i in ix:
        panel[i, "opening"] = dict(build="A", installation=i, passed=0, grade=0)
        for name in names:
            chosen[i, name] = dict(opening="A", selected="B", id=f"{i}.{name}")
            panel[i, name] = dict(build="B", installation=i, passed=4, grade=0.5)
    changed = {"0.league"}
    result = audit.comparison(ix, names, chosen, panel, changed)
    assert result["by_policy"]["league"]["reuse"]["passes"] == 4 * (len(ix) - 1)
    assert result["paired"]["league-sft"]["reuse"]["delta"] == pytest.approx(-0.5 / len(ix))
    panel[0, "opening"]["installation"] = 1001
    with pytest.raises(ValueError, match="paired"):
        audit.comparison(ix, names, chosen, panel, changed)
