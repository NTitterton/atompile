"""Disjoint explanations of impossible requests on the full placement grid."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return importlib.import_module("turn_limits")


def test_minimal_incompatibilities_and_simultaneous_constraints(study):
    # Each progressively larger conflict needs one more operating condition to expose it.
    flags = np.ones((5, 4, 4), dtype=bool)
    for size in range(1, 5):
        for a in range(4):
            flags[size, a, a % size] = False
    failures = {k: np.zeros_like(flags) for k in (*study.HARDWARE, "collision")}
    failures["support"][1:3] = ~flags[1:3]
    failures["clearance"][2:4] = ~flags[2:4]
    failures["collision"][4] = ~flags[4]
    result = study.limits(flags, failures)
    assert result["feasible"] == result["impossible_alone"] == 1
    assert result["incompatible"] == 3
    assert result["smallest_block_by_size"] == [1, 1, 1, 1]
    assert {k: v for k, v in result["minimal_blocks"].items() if v} == {
        "nominal": 1,
        "nominal+near": 1,
        "nominal+near+far": 1,
        "nominal+near+far+reverse": 1,
    }
    omit = result["additional_without"]
    assert omit["support"] == omit["clearance"] == 1
    assert omit["support+clearance"] == 3
    assert result["no_completed_balanced_move"] == 1
    with pytest.raises(ValueError):
        study.limits(~flags, failures)


def test_multiple_blocks_count_one_request(study):
    p = np.array([[[1, 0, 1, 0], [0, 1, 0, 1]]], dtype=bool)
    cause = {k: ~p for k in study.HARDWARE}
    result = study.limits(p, cause)
    assert result["smallest_block_by_size"] == [0, 1, 0, 0]
    assert sum(result["minimal_blocks"].values()) == 4
    assert result["incompatible"] == 1
    assert result["additional_without"]["ratio+phase"] == 0


def test_physical_totals(study):
    for path in Path("reports").glob("turn-limits-*.json"):
        record = json.loads(path.read_bytes())
        role = record["role"]
        group = "train" if role == "play" else role
        grade = Path(f"reports/full-{group}.json")
        assert record["script"] == digest(Path(study.__file__))
        assert record["grading"] == digest(Path(study.scores.__file__))
        assert record["source"] == digest(grade)
        assert (
            record["all"]["total"]["feasible"]
            == json.loads(grade.read_bytes())["roles"][role]["feasible"]
        )
        for key in ("all", "reserved"):
            if key not in record:
                continue
            summary = record[key]
            n = summary["total"]["requests"]
            assert n == (336 if key == "reserved" else study.ta.SIZES[role])
            for name in (
                "feasible",
                "impossible_alone",
                "incompatible",
                "no_completed_balanced_move",
            ):
                assert sum(x[name] for x in summary["by_mesh"].values()) == summary["total"][name]
            for mesh in summary["by_mesh"].values():
                assert mesh["feasible"] + sum(mesh["smallest_block_by_size"]) == mesh["requests"]
                assert mesh["incompatible"] == sum(mesh["smallest_block_by_size"][1:])
                assert mesh["additional_without"]["support+clearance"] >= max(
                    mesh["additional_without"][k] for k in ("support", "clearance")
                )
