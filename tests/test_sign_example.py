"""Check scoring, missing views, prompt isolation and rounded releases."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import pytest

from examples.benchmark import predict_signs as x


def test_export_is_separate_from_grading(monkeypatch):
    original = x.read
    used = []

    def inspect(name):
        used.append(name)
        assert name == "sign-examples"
        return original(name)

    monkeypatch.setattr(x, "read", inspect)
    train, cases = x.inputs()
    assert used == ["sign-examples"]
    assert sum(sum(t["targets"]) for t in train) == 491
    for role in x.FIELD:
        doc = x.export(role, train, cases)
        assert list(doc) == ["questions.jsonl", "practice.jsonl"]
        qs = [json.loads(v) for v in doc["questions.jsonl"].splitlines()]
        assert len(qs) == len({r["id"] for r in qs}) == 784
        assert all(set(q) == {"prompt", "id"} and "four-" not in q["prompt"] for q in qs)
        assert "04+ 39882" in qs[0]["prompt"]
        assert "15+ 38732" in qs[1]["prompt"].split("tooth pair\n")[1].splitlines()[0]
        assert len(doc["practice.jsonl"].splitlines()) == 88
        assert all(
            set(json.loads(v)) == {"prompt", "passes"} for v in doc["practice.jsonl"].splitlines()
        )


def test_rotating_choices_back_before_grading():
    given = [[1, 1, 1, 0, 0, 0, 1, 0]]
    raw = x.replay("forecaster", given)
    views = [json.loads(v) for v in raw.splitlines()]
    assert views[1]["probabilities"] == [1, 0, 0, 0, 1, 0, 1, 1]
    assert x.score("forecaster", raw, given)["brier"] == 0.0
    views[1]["probabilities"][0] = 0.0
    result = x.score("forecaster", x.transfer.lines(views[::-1]), given)
    assert result["brier"] == 1 / 16 / 8 and result["class_errors"] == 0
    assert result["sign_brier"]["15+"] == 1 / 16
    assert result["sign_brier"]["04+"] == 0.0


def test_inspect_most_costly_sign():
    y = [[0, 0, 0, 1, 1, 1, 1, 1]]
    opponent = [[0, 0, 0.25, 1, 1, 1, 0, 1]]
    raw = x.replay("inspector", [[0, 0, 0.5, 0, 0, 0, 0.5, 0]])
    result = x.score("inspector", raw, y, opponent)
    assert result["focused"] == (0.0625 + 1) / 2 and result["largest_weight"] == 0.0625
    assert result["uniform"] == (0.0625 + 1) / 8
    assert result["mixture"] == (result["uniform"] + result["focused"]) / 2
    with pytest.raises(ValueError):
        x.score("inspector", raw, y, None)
    with pytest.raises(ValueError):
        x.score("forecaster", raw, y, opponent)


@pytest.mark.parametrize("role", list(x.FIELD))
def test_reject_missing_duplicate_oversize_and_extra_answers(role):
    raw = x.replay(role, [[0.125] * 8])
    lines = raw.splitlines(keepends=True)
    y = [[1] * 8]
    opponent = [[0] * 8] if role == "inspector" else None
    for bad in (
        b"",
        raw + lines[0],
        raw.replace(lines[2], b""),
        raw.replace(b"0.125", b"true"),
        raw.replace(b"0.125", b"1e400"),
        raw.replace(b"0.125", b"NaN"),
        raw.replace(b"0.125", b"-0.3"),
        raw.replace(b"0.125", b"1.4"),
        raw.replace(b'"id":', b'"extra":0,"id":'),
    ):
        got = x.score(role, bad, y, opponent)
        assert got["invalid"] == 1 and got["issues"]
        if role == "inspector":
            assert got["focused"] == 0.0
        else:
            assert got["class_errors"] == 8 and got["brier"] == 1.0
    answers = x.score(role, raw + b'{"id":"intruder"}\n{"bad"', y, opponent)
    assert answers["issues"] == dict(unknown=1, unreadable_lines=1)
    assert answers["invalid"] == 0
    for bad in (b"." * (x.files.MAX_BYTES + 1), b"\n" * 5000):
        with pytest.raises(ValueError):
            x.score(role, bad, y, opponent)


@pytest.mark.parametrize(
    "row", [[0] * 8, [1] * 8, [1], ["a"] * 8, [True] + [0] * 7, [float("nan")] * 8]
)
def test_invalid_distribution(row):
    assert not x.valid("inspector", row)
    with pytest.raises(ValueError):
        x.replay("inspector", [row])


def test_rounding_and_sign_ties():
    weights = [[0.99999999999, 0, 0, 0, 0, 0, 0, 0]]
    answer = x.score("inspector", x.replay("inspector", weights), [[0] * 8], [[1] * 8])
    assert answer["focused"] == 1.0
    raw = x.replay("forecaster", [[0.5] * 8])
    result = x.score("forecaster", raw, [[0, 0, 1, 1, 1, 1, 1, 1]])
    assert result["class_errors"] == 2 and result["brier"] == 0.25


def test_recover_targets_independently():
    axes = {}
    for i, (label, twist) in enumerate(
        zip(x.LABELS, [20, 40, 19.99, 40.01, None, 32, 33, 34], strict=True)
    ):
        axes[label] = dict(
            valid=twist is not None,
            returns=i != 5,
            along_mdeg=twist,
            passed=i in (0, 1, 6, 7),
            status="stopped" if i == 4 else "resolved",
            estimate_mdeg=31.0,
            load=1070 if i % 2 == 0 else -1070,
        )
    example = dict(name="fresh", inputs=dict(mass_mDa=120000000, estimate_udeg=[31000] * 8))
    trial = dict(mass_mDa=120000000, directions=axes, nominal_pN_nm=1070, successes=4, passed=False)
    panel = dict(new=["fresh"], reused=[], results=dict(fresh=trial), states=17, repeated=17)
    assert x.outcomes([example], panel) == [[1, 1, 0, 0, 0, 0, 1, 1]]
    for changes in (
        dict(load=-1070),
        dict(passed=False),
        dict(along_mdeg=None),
        dict(status="stopped"),
        dict(estimate_mdeg=30.9),
    ):
        bad = deepcopy(panel)
        bad["results"]["fresh"]["directions"]["04+"].update(changes)
        with pytest.raises(ValueError):
            x.outcomes([example], bad)


def test_verify_both_roles():
    y = [[1, 0, 1, 1, 0, 0, 1, 0]]
    forecasts = dict.fromkeys(["league", *map(str, range(16))], [[0.5] * 8])
    players = dict.fromkeys(
        forecasts, dict(brier=0.25, signs=dict.fromkeys(x.LABELS, dict(brier=0.25)))
    )
    probes = dict.fromkeys(map(str, range(12)), [[0.125] * 8])
    inspectors = dict.fromkeys(probes, dict(focused=0.25, mixture=0.25))
    grades = dict(players=players, inspectors=dict(uniform=0.25, players=inspectors))
    policies = dict(forecaster=forecasts, inspector=probes)
    assert x.verify(y, policies, grades)["checked"] == 29
    forecasts["league"] = [[0.6] * 8]
    with pytest.raises(ValueError):
        x.verify(y, policies, grades)


def test_from_published_grades():
    if "eight-signs" not in x.PINS:
        pytest.skip("Awaiting signed outcomes")
    _, cases = x.inputs()
    y, policies, grades = x.answers(cases)
    result = x.verify(y, policies, grades)
    assert result["checked"] == 29
    fore = result["scores"]["forecaster"]
    assert math.isclose(
        fore["league"] - fore["logistic"], grades["primary"], abs_tol=1e-9, rel_tol=0
    )
