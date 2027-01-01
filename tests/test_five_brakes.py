"""Five Brakes public reader, including literal replay of the energy sum convention."""

import json
from dataclasses import replace

import numpy as np
import pytest

from atompile import brake_choices as choose
from atompile import brake_tasks as tasks
from atompile import five_brakes as a

d = a.d
p = a.p
DRAFT = "21X1011122020Y31"


def result(mask, trace="e" * 64):
    n = mask.bit_count()
    return a.scores.Result(
        (mask, mask, mask, (1 << 128) - 1, mask),
        np.tile(np.array([[5_000_000, 4_000_000, 2_500_000]], np.int64), (n, 1)),
        trace,
    )


def test_prompts_are_blind_and_start_alignment(monkeypatch):
    assert a.prompt.SIZES == d.SIZES
    rows = list(a.starts())
    assert len(rows) == 128 and len({tuple(v.values()) for v in rows}) == 128
    assert rows[-1] == dict(start=127, opening=15, drive="torque", condition="cold_reverse")
    assert [v["opening"] for v in rows] == list(np.arange(16).repeat(8))
    policy = json.loads(p.CFG.read_bytes())["encoding"]
    draft = [d.pattern(d.REFERENCE, pair) for pair in d.PAIRS]
    expected = [a.question("repeat", i, k, policy) for i, k in enumerate(draft)]

    def take(db, name, split):
        assert (name, split) == ("questions", "repeat")
        yield from expected

    monkeypatch.setattr(a.joined, "rows", take)
    assert list(a.questions(None, "repeat")) == expected
    assert expected[0]["markers"][1] == " 01:001/010@01:450="
    expected[4]["drawing"] = expected[3]["drawing"]
    with pytest.raises(ValueError):
        list(a.questions(None, "repeat"))
    with pytest.raises(ValueError):
        next(a.questions(None, "invalid"))


@pytest.mark.parametrize("n", [0, 1, 3, 64, 126, 127, 128])
def test_trial_restart_and_order(n):
    mask = ((1 << n) - 1) << (128 - n)
    r = result(mask)
    row = a.screen("0" * 16, r)
    assert row["starts"] == list(range(128 - n, 128))
    assert row["robust"] == n and row["credit"] == 500_000 * n
    assert r.pack() == a.recover(row).pack()
    for key, v in [
        ("trace", "a" * 63),
        ("robust", True),
        ("starts", row["starts"] + [1]),
        ("openings", [1] * 16),
        ("sums_micro_eV", [[True, 1, 1]]),
        ("pass_masks", ["f" * 33] * 5),
    ]:
        with pytest.raises(ValueError):
            a.recover(dict(row, **{key: v}))


def test_single_game_equals_registered_table_for_every_action_and_opening():
    rows = {word: result((1 << (i * 8)) - 1) for i, word in enumerate(d.choices(DRAFT))}
    rec = a.payoff("train", 0, DRAFT, rows)
    table = tasks.matrix([DRAFT], rows)
    game = a.Game(
        rec["id"], rec["drawing"], tuple(map(tuple, rec["openings"])), tuple(rec["robust"])
    )
    assert table.tolist() == [rec["openings"]]
    for j, k in enumerate(d.ACTIONS):
        for i in range(16):
            q = game.play(k, i)
            assert q["robust"] == j * 8
            assert q["rank"] == 16 - j
            assert q["score"] == j / 32
            assert q["word"] == d.complete(DRAFT, k)
            assert q["local"] == (0.5 if i < j else 0)
            assert q["regret"] == (0.5 if j <= i < 15 else 0)
            assert q["gap"] == (15 - j) / 32
    for bad in (("04", 0), ("0", 0), (0, 1), ("00", True), ("11", 16)):
        with pytest.raises(ValueError):
            game.play(*bad)
    with pytest.raises(ValueError):
        replace(game, robust=(0,) * 16)
    with pytest.raises(ValueError):
        replace(game, openings=game.openings[:-1])


def test_full_logit_groups_and_submissions(monkeypatch):
    gen = np.random.default_rng(2701)
    shape = (120, 32)
    scores = {k: gen.normal(size=shape).astype(np.float32) for k in p.names()}
    rows = list(a.readout("repeat", scores))
    assert len(rows) == 2280
    monkeypatch.setattr(a.joined, "rows", lambda db, name, part: iter(rows))
    ret = a.recover_readout(None, "repeat")
    assert all(ret[k].tobytes() == v.tobytes() for k, v in scores.items())
    r = choose.forecasts(ret)
    votes = {k: [d.ACTIONS[choose.winner(q)] for q in v] for k, v in r["designer"].items()}
    votes.update(dict.fromkeys(["constant", "local", "position", "zero"], ["00"] * 120))
    inspect = {k: [choose.winner(q) for q in v] for k, v in r["inspector"].items()}
    data = dict(
        votes=dict(repeat=votes), challenges=dict(repeat=inspect), probabilities=dict(repeat=r)
    )
    actions = list(a.moves(data, "repeat"))
    assert len(actions) == 120 * 29
    assert sum(not x["probabilities"] for x in actions) == 120 * 4
    inspect["league"][0] = (inspect["league"][0] + 1) % 16
    with pytest.raises(ValueError):
        list(a.moves(data, "repeat"))
    rows[-1]["logits"][-1] = float("nan")
    with pytest.raises(ValueError):
        a.recover_readout(None, "repeat")


@pytest.mark.parametrize("x,y", [(24, 1), (27, 2), (25, 3), (25.0, 1), (26, False)])
def test_unexpected_count(x, y):
    with pytest.raises(ValueError):
        a.sizes(x, y)


def test_drawings_and_real_payoffs():
    if not d.PLAN.is_file():
        pytest.skip("Pending filed two-cut drawings")
    group = json.loads(d.PLAN.read_bytes())["drafts"]
    assert all(len(d.names(v, k)) == d.DRAWINGS[k] for k, v in group.items())
    if not p.TASKS.is_file():
        pytest.skip("Pending training panel")
    item = json.loads(p.TASKS.read_bytes())
    table = tasks.unpack(item["matrix"])
    for i, w in enumerate(group["train"]):
        q = a.Game(a.prompt.ident("train", i), w, tuple(map(tuple, table[i].tolist())), (128,) * 16)
        assert q.play("12", 1)["score"] == int(table[i, 6].sum()) / a.UNIT
