"""Recreate adaptive choices from raw floats and reject malformed histories."""

import itertools
from decimal import localcontext

import numpy as np
import pytest

from atompile import eight_choices as v
from atompile.fetch import digest

e, p = v.e, v.p
PLAN = "09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051"
TASKS = "9bcfc7ed62c7d9a0a2623472c4d3366e166bf4cb1ccb2a4fbf8b1a312a91aaa2"


def zeros():
    return {name: np.zeros((120, 32), np.float32) for name in v.DESIGNERS}


def test_order_counts_and_scales():
    a, b = [list(v.groups(r)) for r in [False, True]]
    assert a[0] == b[0] == (0, "shared")
    assert len(a) == len(b) == len(set(a) & set(b)) == 36
    for i in range(1, 8):
        assert (
            [w for j, w in a if j == i] == [w for j, w in reversed(b) if j == i] == list(e.NEURAL)
        )
    assert v.CELLS == 1_382_400 and e.GAMES == 7680
    assert p.SCALE == 10**12
    assert v.batch_order(False) == [0, 16, 32, 48, 64, 80, 96, 112]
    assert v.batch_order(True) == v.batch_order(False)[::-1]
    for args in [(-1, "league"), (0, "base"), (False, "shared"), (8, "base"), (1, "local")]:
        with pytest.raises(ValueError):
            v.key(*args)


def test_decimal_probabilities_reproduce_original_rules():
    rng = np.random.default_rng(8899)
    scores = {k: rng.normal(size=(120, 32)).astype(np.float32) for k in p.names()}
    original = v.game.forecasts(scores)["designer"]
    array = v.unpack(v.pack({k: scores[k] for k in v.DESIGNERS}))
    with localcontext() as ctx:
        ctx.prec = 7
        for name in e.NEURAL:
            target = "league" if name == "simultaneous" else name
            assert v.forecast(array, name) == original[target]


@pytest.mark.parametrize(
    "case", ["extra", "missing", "infinite", "large", "dtype", "width", "rows", "base64"]
)
def test_bad_logits(case):
    x = zeros()
    if case == "extra":
        x["inspector"] = x["base"]
    if case == "missing":
        x.pop("base")
    if case == "infinite":
        x["base"][0, 0] = np.nan
    if case == "large":
        x["base"][2, 3] = 10001
    if case == "dtype":
        x["base"] = x["base"].astype(float)
    if case == "width":
        x["base"] = x["base"][:, :31]
    if case == "rows":
        x["base"] = x["base"][:119]
    if case == "base64":
        raw = v.pack(x)
        raw["base"] = "@" * len(raw["base"])
        with pytest.raises(ValueError):
            v.unpack(raw)
    else:
        with pytest.raises(ValueError):
            v.pack(x)


def test_actions_see_only_past_choices():
    assert digest(e.PLAN) == PLAN
    origin = e.locked(PLAN)
    board, _, _ = v.game.tasks.locked(TASKS)
    raw = zeros()
    raw["base"][:, 1] = 1
    for k in v.DESIGNERS[1:]:
        raw[k][:, 1] = 1
        if "league" in k:
            raw[k][:, 31] = 2
        if "fixed" in k:
            raw[k][:, 13] = 3
    archive = v.pack(raw)
    seen = {}

    def read(turn, who, drafts):
        if (turn, who) in seen:
            assert seen[(turn, who)] == drafts
        seen[turn, who] = drafts
        return archive

    doc = v.simulate(origin, board["model"], read)
    assert len(seen) == 36 and v.simulate(origin, board["model"], read, True) == doc
    for turn in range(1, 8):
        assert seen[turn, "league"] != seen[turn, "simultaneous"]
        for i, word in enumerate(origin):
            assert seen[turn, "simultaneous"][i] == e.d.pattern(word, e.order(i)[turn])
    for player, answer in [
        ("league", "33"),
        ("simultaneous", "33"),
        ("fixed", "12"),
        ("base", "00"),
        ("supervised", "00"),
        ("constant", "00"),
    ]:
        assert doc["actions"][player] == [[answer] * 120] * 8
        for i, final in enumerate(doc["frames"][player][-1]):
            assert all(final[a] + final[b] == answer for a, b in e.order(i))
    all_drafts = set(itertools.chain.from_iterable(seen.values()))
    assert doc["unique_model_prompts"] == len(all_drafts) <= 4320
