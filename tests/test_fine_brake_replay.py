"""Test the links between earlier ballots, repeat fields and the new nominations."""

import hashlib
import json
from pathlib import Path

import pytest

from atompile import fine_brake_replay as r

m = r.m


@pytest.fixture(scope="module")
def plans():
    docs = {}
    pins = {}
    for key, v in m.PLANS.items():
        if key == "finals":
            docs[key] = {}
            pins[key] = "0" * 64
            continue
        file = (
            Path("configs", v[6:] + ".json")
            if v.startswith("rules-")
            else Path("reports", v + ".json")
        )
        bits = file.read_bytes()
        docs[key] = json.loads(bits)
        pins[key] = hashlib.sha256(bits).hexdigest()
    return docs, pins


def test_original_assignments(plans):
    docs, pins = plans
    assert len(r.check_fields(docs, pins)["test"]) == 480
    with pytest.raises(ValueError):
        r.check_fields(dict(reversed(docs.items())), pins)
    with pytest.raises(ValueError):
        r.require(docs, pins)


@pytest.mark.parametrize(
    "key",
    [
        "rules",
        "answers",
        "random",
        "fine",
        "survey_rules",
        "random_rules",
        "motors",
        "roster",
        "tasks",
        "votes",
    ],
)
def test_disconnected_plan(plans, key):
    docs, pins = plans
    with pytest.raises(ValueError):
        r.check_fields(docs, pins | {key: "1" * 64})


def test_moved_cut(plans):
    docs, pins = plans
    panel = docs["answers"]
    bad = panel | {"drawings": panel["drawings"][::-1]}
    with pytest.raises(ValueError):
        r.check_fields(docs | {"answers": bad}, pins)


def test_ranks_and_reference(plans):
    docs, _ = plans
    s = docs["survey"]
    recorded = list(m.rankings(docs["roster"]["order"], s["tables"], s["prior"] | s["nominations"]))
    assert len(recorded) == 1128
    entries = {x["entry"]: x for x in recorded if x["entry"]}
    assert entries["full"]["coarse_rank"] == 395 and entries["full"]["joint_rank"] == 1
    a = entries["matched"]
    assert a["coarse_rank"] == 215 and a["joint_rank"] == 2 and a["qualified"]
    assert a["passes"] == [81, 90, 90, 84]
    assert a["shared"] == 73 and a["vs_uniform_gained"] == 11 and a["vs_uniform_lost"] == 5
    assert sum(x["qualified"] for x in recorded) == 1
    assert max(a["candidate_micro_eV"][0]) > 2**32
    for field in ("reference_micro_eV", "candidate_micro_eV"):
        assert len(a[field]) == 2 and all(len(v) == 2 and 0 < v[0] <= v[1] for v in a[field])


def test_exact_record_equality():
    r.compare([{"v": 1}], [{"v": 1}])
    for b in ([], [{"v": True}], [{"v": 1.0}], [{"v": 1}, {"v": 2}]):
        with pytest.raises(ValueError):
            r.compare([{"v": 1}], b)
