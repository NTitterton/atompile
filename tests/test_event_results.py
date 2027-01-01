"""Reader checks which need neither model checkpoints nor response files."""

from __future__ import annotations

import copy

import pytest

from atombench import files
from atompile import event_results as r

DIGEST = "a" * 64
FULL = "f" * 32


def encoded(**kwargs):
    return files.encode(kwargs).decode()


def test_inventory():
    assert set(r.METRICS) == set(r.questions.EVENTS)
    assert sum(r.COUNTS["answers"].values()) == 126336
    assert sum(r.COUNTS["scores"].values()) == 126
    cfg = r.policy.settings()
    for split in r.questions.EVENTS:
        keys = r.players(split)
        assert len(keys) == len(set(keys)) == 14
        assert keys[0] == r.BASE and keys[-1] == "inkling/base"
        assert keys[:10] == tuple("gpt-oss/" + p for p in r.policy.players(cfg, split, "gpt-oss"))
        assert sum(r.identity(split, p)["ensemble"] for p in keys) == 3
        assert sum(r.identity(split, p)["seed"] is not None for p in keys) == 9
    with pytest.raises(ValueError):
        r.identity("preserve", "gpt-oss/fixed-2731506")
    with pytest.raises(ValueError):
        r.identity("support_load", "inkling/league")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("choice", [0.25] * 4),
        ("weights", [0.125] * 8),
        ("axes", [[0.25] * 4] * 4),
        ("probabilities", [1.0] * 8),
        ("checks", list(range(48))),
        ("torque_pN_nm", 1040),
        ("move", 47),
    ],
)
def test_values(field, value):
    assert r.valid(field, value)
    assert not r.valid(field, False)
    assert not r.valid(field, [1, 2, 3])
    if isinstance(value, list):
        assert not r.valid(field, value[:-1])
        wrong = copy.deepcopy(value)
        wrong[0] = False
        assert not r.valid(field, wrong)


@pytest.mark.parametrize("value", ['{"a":true,"a":1}', '{"a":NaN}', '{"a": 1}', "[]", ""])
def test_canonical(value):
    with pytest.raises(ValueError):
        r.unpack(value)


def draft(p, i, after):
    key = "d." + str(i)
    return r.answer(
        r.PRIMARY,
        p,
        i,
        key,
        DIGEST,
        encoded(id=key, move=0 if p == r.BASE else 1),
        before=f"{3:032x}",
        after=f"{after:032x}",
    )


def test_strict_and_shared():
    x = [draft(r.BASE, i, v) for i, v in enumerate([3, 7, 7, 3, 7])]
    y = [draft(r.LEAGUE, i, v) for i, v in enumerate([11, 13, 7, 3, 5])]
    assert y[1]["gained"] == 2 and y[1]["lost"] == 1 and not y[1]["win"]
    assert r.draft_pair(x, y) == dict(
        drafts=5, common=1, neither=1, gained=1, lost=2, net=-1, moved=5, two_sided=1.0
    )
    assert r.draft_pair(y, x)["net"] == 1
    assert r.draft_pair(x, x)["moved"] == 0
    with pytest.raises(ValueError):
        r.draft_pair(x, y[::-1])
    y[0]["before"] = FULL
    with pytest.raises(ValueError):
        r.draft_pair(x, y)


def test_inspector():
    v = encoded(id="0", checks=[127] * 48)
    opts = dict(before=f"{1 << 127:032x}", caught_mask="f" * 12)
    row = r.answer("inspect_test", r.LEAGUE, 0, "0", DIGEST, v, **opts)
    assert row["win"] is None and row["after"] is None
    with pytest.raises(ValueError):
        r.answer("inspect_test", r.LEAGUE, 0, "0", DIGEST, encoded(id="0", checks=[0] * 48), **opts)
    for attr, val in [("before", "1"), ("caught_mask", "f" * 13), ("after", FULL)]:
        with pytest.raises(ValueError):
            r.answer("inspect_test", r.LEAGUE, 0, "0", DIGEST, v, **(opts | {attr: val}))


def test_group_size():
    for split, units in [
        ("preserve", 2048),
        ("sign_forecast", 196),
        ("support_load", 80),
        ("torque_forecast", 4),
    ]:
        score = {r.METRICS[split][0]: 0, "invalid": 0}
        if split == "preserve":
            score = dict(score=score)
        if split.startswith("torque_"):
            score = dict(result=score, invalid=0)
        record = r.score(split, r.BASE, encoded(issues={}, **score), DIGEST)
        assert record["units"] == units
        with pytest.raises(ValueError):
            r.score(split, r.BASE, encoded(issues=dict(missing=1), **score), DIGEST)
    assert not r.same(dict(b=0), dict(b=False))


def test_integer_majority_and_soft_vote():
    assert r.aggregate("move", [4, 1, 1]) == 1
    assert r.aggregate("checks", [[3, 1], [2, 3], [1, 3]]) == [3, 3]
    assert r.aggregate("choice", [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]) == [2 / 3, 1 / 3]
    assert r.aggregate("axes", [[[0.5, 0.5]]] * 3) == [[0.5, 0.5]]


def test_bad_replies():
    for reply in [
        encoded(id="0", move=48),
        encoded(id=0, move=0),
        encoded(id="0", move=0, why=""),
        encoded(id="0", move=True),
    ]:
        with pytest.raises(ValueError):
            r.answer("preserve", r.BASE, 0, "0", DIGEST, reply, before=FULL, after=FULL)
    with pytest.raises(ValueError):
        r.answer(
            "torque_bid", r.BASE, 0, "0", DIGEST, encoded(id="0", torque_pN_nm=1000), before=FULL
        )
    with pytest.raises(ValueError):
        r.evidence("nowhere", sha256="x")
    with pytest.raises(ValueError):
        r.compare(None, "inspect_test")
