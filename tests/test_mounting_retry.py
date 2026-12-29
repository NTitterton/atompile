"""Choosing with one integration and grading on another can reverse a gain."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import guide, shim_game


@pytest.fixture
def retry(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import mounting_retry

    return mounting_retry


def game(i, scores):
    return dict(
        id=f"train.{i:04d}",
        stage="train",
        candidate=list(range(6)),
        score=scores,
        passed=[[1] * 8 if v == 1 else [1] * int(v * 16) + [0] * (8 - int(v * 16)) for v in scores],
        installation={"start": i},
        prompt=str(i),
        machines=[],
    )


def test_backups_are_complementary(retry):
    a = game(0, [1, 1, 0, 0, 0, 0])
    b = game(1, [1, 1, 0, 0, 0, 0])
    c = game(2, [0, 0, 1, 0, 0, 0])
    rule = retry.choose_pair([a, b, c])
    assert (rule["first"], rule["retry"]) == ("A", "C")
    assert rule["score"][1] > rule["score"][2]
    assert rule["with_retry"][2] == 1
    assert retry.choose_pair([a])["retry"] == "B"
    with pytest.raises(ValueError):
        retry.choose_pair([dict(a, stage="test")])


def test_missing_duplicate_and_tie(retry):
    rule = dict(first="E", retry="A")
    rows = [
        game(i, [v, 0, 0, 0, u, 0])
        for i, (u, v) in enumerate(((1, 0), (0, 0), (0, 1), (0.25, 0), (0, 0)))
    ]
    rows[-1]["candidate"][4] = 0
    assert retry.decide(rows, rule) == [None, False, True, False, None]
    val = retry.evaluate(rows, rows, rule)
    assert val["launches"] == 64
    assert val["retries"] == 3
    assert val["switched"] == [2]
    assert val["gained"] == 1 and val["lost"] == 0
    assert val["gain"]["mean"] == pytest.approx(0.2)
    assert val["shift"]["mean"] == 0
    with pytest.raises(ValueError):
        retry.evaluate(rows, rows[::-1], rule)


def test_no_reselection_after_change(retry):
    rule = dict(first="E", retry="A")
    before = [game(i, [1, 0, 0, 0, 0.25, 0]) for i in range(3)]
    after = [game(i, [0, 0, 0, 0, 1, 0]) for i in range(3)]
    out = retry.evaluate(before, after, rule)
    assert out["launches"] == 48
    assert out["lost"] == out["worse"] == 3
    assert out["gain"] == dict(mean=-1, low=-1, high=-1)
    assert out["shift"]["mean"] == -1.75
    assert out["left_on_table"]["mean"] == 1


@pytest.fixture
def tables(monkeypatch, retry):
    # Change the best letter only on the excluded sites.
    train = [
        game(i, [0, 0, 0, 0, 1, 0] if i in retry.SUBSET else [1, 0, 0, 0, 0, 0])
        for i in range(1536)
    ]
    for i, t in enumerate(train):
        t["installation"] = dict(zip(shim_game.AXES, [i % 8, i / 1536, 0, 0, 0, 0], strict=True))
    data = {
        k: {i: dict(train[i], stage=k, id=f"{k}.{i:04d}") for i in range(4, 4 + n)}
        for k, n in retry.labels.SIZES.items()
    }
    monkeypatch.setattr(retry.pairs, "check_game", lambda item: None)
    return (
        train,
        list(data["resolution"].values()),
        [r for group in data.values() for r in group.values()],
    )


def test_fit_and_repeat_groups_are_disjoint(retry, tables):
    out = retry.panels(*tables)
    assert out["rule"]["first"] == "A" and out["rule"]["games"] == 1408
    assert out["rule"]["score"] == [1, 0, 0, 0, 0, 0]
    assert len(out["comparisons"]) == 12
    assert out["comparisons"]["resolution-quarter"]["sites"] == 128
    assert out["comparisons"]["resolution-deep"]["sites"] == 64


@pytest.mark.parametrize("part", ["original", "diagnostic", "duplicate", "outcome"])
def test_require_exact_joins(retry, tables, part):
    t, d, u = deepcopy(tables)
    if part == "original":
        t[142]["stage"] = "test"
    elif part == "diagnostic":
        d[5]["prompt"] = "new"
    elif part == "duplicate":
        t[134]["installation"] = t[4]["installation"]
    else:
        u[0] = dict(u[0], score=[0] * 6)
    with pytest.raises(ValueError):
        retry.panels(t, d, u)


def test_shims_control(retry):
    root = shim_game.DIRECTORY
    if "shims" not in guide.read()["editions"] or not all(
        (root / "data" / k / v).exists() for k, v in retry.pairs.RESOLUTION
    ):
        pytest.skip("Fetch the Shims training and resolution games")
    result = retry.run(root.parent, original=True)
    rule = result["rule"]
    assert rule["first"] == "E" and rule["retry"] == "A"
    assert np.isclose(rule["with_retry"][0], 10269 / (1408 * 16))
    cheap = result["comparisons"]["train-resolution"]
    assert (cheap["retries"], len(cheap["switched"]), cheap["better"], cheap["worse"]) == (
        121,
        24,
        15,
        3,
    )
    assert cheap["gain"]["mean"] == 0.02734375
    assert result["comparisons"]["resolution-resolution"]["selected_complete"] == 16
