"""Reading and removing only the requested pre-decision evidence."""

import copy
from pathlib import Path

import pytest

from nanollm.rival import program
from nanollm.workshop import sensors as s


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("unseated", "unseated"),
        ("slipped bad - - - - - -", "slipped"),
        ("collision bad 1 0 22 .61 .01 -", "collision"),
        ("completed bad 1 .32 9 .65 .01 -", "work_balance"),
        ("completed ok 1 .32 9 .65 .001 .60", "clearance"),
        ("completed ok 1 .32 8.01 .68 .001 .60", "support"),
        ("completed ok 1.060 .32 7 .68 .001 .60", "ratio"),
        ("completed ok .97 .31 7 .69 .001 .60", "phase"),
        ("completed ok 1.05 .30 8 .68 .001 .60", None),
    ],
)
def test_interpret(line, expected):
    assert s.first_failure("warm+ " + line, "warm+") == expected


def test_conditional_inputs():
    first = ["metadata"] * 6
    last = ["A pass requires completion"] + ["rules"] * 10
    cold = "Closest cold-start pair H123 to C34."
    launches = [
        s.HEADER,
        "warm+ completed ok 1 0 10 .71 .0001 .50",
        "warm- completed ok 1 0 9 .65 .0001 .50",
        "cold+ completed ok 1 0 6 .71 .0001 .50",
        "cold- completed ok 1 0 6 .71 .0001 .50",
    ]
    prompt = "\n".join(first + [cold] + launches + last)
    variants, answer = s.variants(prompt)
    assert program.FAULTS[answer] == "clearance"
    assert variants == dict(
        full=prompt,
        table="\n".join(first + launches + last),
        contact="\n".join(first + [cold] + last),
        blind="\n".join(first + [s.BLIND] + last),
    )
    for edit in (
        prompt.replace("cold+", "cold-"),
        prompt.replace("H123", "C34").replace("warm+", "bad"),
        prompt.replace(".65", "nan"),
        prompt.split("\n", 1)[1],
    ):
        with pytest.raises(ValueError):
            s.variants(edit)


def test_paired_probe():
    a = [0.6] + [0.05] * 8
    b = [0.04, 0.61] + [0.05] * 7
    items = [
        dict(
            index=i,
            inputs={p: f"{p}/{i}" for p in s.PROMPTS},
            diagnosis=0,
            interpreted=0,
            reference=dict.fromkeys(s.POLICIES, a),
        )
        for i in range(96)
    ]
    records = {
        p: dict(
            identity=s.identity([r["inputs"][p] for r in items]),
            policies={k: [a if p == "full" else b] * 96 for k in s.POLICIES},
        )
        for p in s.PROMPTS
    }
    result = s.measure(items, records)
    assert result["primary"]["delta"] == pytest.approx(2.708050201)
    assert result["primary"]["higher"] == 96
    assert result["results"]["sft"]["paired"]["full-table"]["correct"]["interval"] == [1.0, 1.0]
    assert result["results"]["base"]["reproduction"] == dict(same_first=96, max_error=0.0)
    for v in ([1.0] * 9, [float("nan")] + a[1:], a[:-1], a[:-1] + [-0.05]):
        with pytest.raises(ValueError):
            s.check([v], 1)
    for key in ("inputs", "diagnosis", "index"):
        altered = copy.deepcopy(items)
        altered[8][key] = dict.fromkeys(s.PROMPTS, "other") if key == "inputs" else -1
        with pytest.raises(ValueError):
            s.measure(altered, records)
    with pytest.raises(ValueError):
        s.measure(items, {k: r for k, r in records.items() if k != "table"})


def test_public_sensor_prompts():
    db = Path("artifacts/experiments/repairs")
    if not (db / "manifest.json").exists():
        pytest.skip("Optional public Repairs data")
    cases = s.examples(db)
    assert len(cases) == 96
    assert all(r["diagnosis"] == r["interpreted"] for r in cases)
