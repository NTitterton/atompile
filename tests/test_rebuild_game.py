"""Policy inputs must precede screening. Deployment never uses the finer verdicts."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from atompile import rebuild_game as g
from nanollm.gears.tournament import fingerprint
from nanollm.rival.game import Installation
from nanollm.workshop import drive_replay
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_inputs as inputs


def label(passed):
    return dict(passed=list(map(int, passed)), work=0.0)


def example(i=0, stage="train", *, complete=False, site=None):
    if site is None:
        site = Installation(0, 0.67, -0.12, 0.0, i / 4096, 1.0)
    first = "11111111" if complete else "10100010"
    second = "11110000"
    third = "01010100"
    if g.menu(asdict(site))[1] == g.menu(asdict(site))[2]:
        third = second
    y = [label(b) for b in (first, second, third, "00000000", "11111111", "01010101", "11111110")]
    return inputs.game_row(stage, i, site, y[0], y)


def test_eligibility_and_ties():
    row = example()
    assert g.retained(row).tolist() == [1, 0, 0, 4, 5, 6]
    assert g.outcomes(row)[1].tolist() == row["feedback"]
    assert g.outcomes(row)[1].tolist() != row["passed"][2]
    assert g.matrix(row).mean(1).tolist() == [0.25, 0.1875, 0.1875, 1, 0.25, 0.4375]
    assert g.matrix(row)[1].tolist() == [0.5, 0, 0.5, 0, 0, 0, 0.5, 0]
    complete = example(complete=True)
    assert not g.retained(complete).any()
    assert (g.matrix(complete) == 1).all()
    for mode in ("test", "refine", "endurance"):
        with pytest.raises(ValueError, match="20 fs"):
            g.matrix(example(stage=mode))


def test_new_menu_and_original_triples():
    for s in (*r.sites()["train"], *r.sites()["test"]):
        x = asdict(s)
        menu = g.menu(x)
        assert menu[:3] == [
            dict(zip(g.drive_choices.FIELDS, r.shims.choices(s)[j].vector, strict=True))
            for j in (4, 0, 3)
        ]
        assert [list(b.values()) for b in menu] == [b.vector for b in r.menu(s)]
    for v in (0.0, -0.91, 1.0):
        x = Installation(7, v, v, v, v, v)
        for move, b in zip(g.MOVES, r.menu(x), strict=True):
            assert drive_replay.request(g.request(asdict(x), move)) == (b, x)
    with pytest.raises(ValueError):
        g.request(asdict(x), "draft")


def test_duplicate_actions():
    row = example(site=Installation(1, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert row["candidate"] == [0, 1, 1, 2, 3, 4, 5]
    assert row["machines"][1] == row["machines"][2]
    row["work"][2] = 0.1
    with pytest.raises(ValueError, match="one physical"):
        g.validate(row, "train", 0)


def test_prompt_is_pre_screen():
    a = example(stage="screen")
    b = deepcopy(a)
    b["passed"][1:] = b["passed"][1:][::-1]
    b["score"] = g.scores(b["passed"]).tolist()
    g.validate(b, "screen", 0)
    assert a["prompt"] == b["prompt"] == g.prompt(a["installation"], a["feedback"])
    assert not np.array_equal(g.matrix(a), g.matrix(b))
    assert g.swap(a["feedback"]) == [0, 1, 0, 1, 0, 0, 0, 1]
    assert g.swap(g.swap(a["feedback"])) == a["feedback"]
    assert a["prompt"] != g.prompt(a["installation"], g.swap(a["feedback"]))
    assert a["feedback"] == a["passed"][0]


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "stage",
        "source_id",
        "prompt",
        "feedback",
        "machines",
        "work",
        "candidate",
        "score",
        "passed",
    ],
)
def test_changed_inputs(field):
    r = example()
    if field == "machines":
        r[field][2]["s8_mask"] = 128
    elif field == "feedback":
        r[field][0] = 0
    elif field == "score":
        r[field][1] = 1.0
    elif field == "work":
        r[field][2] = float("nan")
    elif field == "candidate":
        r[field][3] = 2
    elif field == "passed":
        r[field][1][3] = 3
    else:
        r[field] = "copied"
    with pytest.raises(ValueError):
        g.validate(r, "train", 0)


def test_draft_independent_of_cuts():
    site = Installation(3, -0.5, 0.5, -0.5, -0.5, 0.1)
    label1 = label("00101111")
    observation = inputs.observation(site, label1)
    assert observation == (asdict(site), label1["passed"])
    with pytest.raises(ValueError):
        g.prompt(asdict(site), [1] * 7)
    with pytest.raises(ValueError):
        g.prompt(asdict(site), [1.0] * 8)
    with pytest.raises(ValueError):
        g.conditions(dict(**asdict(site), passed=[1] * 8))
    with pytest.raises(ValueError):
        g.conditions(dict(asdict(site), load=1.01))


def test_disjoint_join():
    x = r.sites()["train"]
    old = [None] * 1536
    new = []
    for i, (s, j) in enumerate(zip(x, g.SOURCES, strict=True)):
        row = example(i, site=s)
        prev = dict(id=row["source_id"], stage="train", installation=row["installation"])
        for k in ("passed", "work", "machines"):
            seq = [None] * 6
            for old_slot, new_slot in zip((4, 0, 3), range(3), strict=True):
                seq[old_slot] = row[k][new_slot]
            prev[k] = seq
        old[j] = prev
        new.append(
            [
                dict(work=w, passed=y)
                for w, y in zip(row["work"][3:], row["passed"][3:], strict=True)
            ]
        )
    games = inputs.assemble(old, new)
    assert len(games) == 1408 and games[4]["source_id"] == "train.0132"
    assert games[4] == example(4, site=x[4])
    assert games[-1]["source_id"] == "train.1535"
    old[132]["installation"] = old[133]["installation"]
    with pytest.raises(ValueError, match="order"):
        inputs.assemble(old, new)
    with pytest.raises(ValueError):
        inputs.assemble(old, new[1:])


def test_knn_uses_only_relevant_training_data():
    train = [example(i) for i in range(64)]
    for item in train[32:]:
        item["feedback"] = g.swap(item["feedback"])
        item["passed"][0] = item["feedback"]
        item["prompt"] = g.prompt(item["installation"], item["feedback"])
        item["passed"][4], item["passed"][3] = item["passed"][3], item["passed"][4]
        item["score"] = g.scores(item["passed"]).tolist()
    rules = g.Rules(train)
    obs = train[0]["installation"], train[-1]["feedback"]
    assert rules.propose(*obs, "neighbors")[1].tolist() == list(range(32))
    assert rules.propose(*obs, "feedback")[1].tolist() == list(range(32, 64))
    assert rules.controls([obs]) == dict(always_a=[0], fixed=[2], neighbors=[3], feedback=[2])
    assert rules.controls([(train[0]["installation"], train[0]["feedback"])])["feedback"] == [3]
    with pytest.raises(ValueError):
        g.Rules(train[:31])
    with pytest.raises(ValueError):
        g.Rules([example(stage="test")] + train[1:])


def test_frozen_deployment():
    rows = [example(0, "screen"), example(1, "screen", complete=True)]
    choices = dict(
        observations=fingerprint(inputs.observations(rows)),
        controls={k: [0, 0] for k in g.METHODS},
        observed=dict(choices={"base": [1, 0], "2731503-tester": [6, 6]}),
        swapped=dict(choices={"base": [3, 1], "2731503-tester": [5, 5]}),
    )
    result = inputs.deployment(rows, choices)
    assert result["retries"] == 1 and result["launches"] == 24
    assert result["installed"]["observed"]["base"] == [0, 0]
    assert result["installed"]["swapped"]["base"] == [4, 0]
    assert result["installed"]["observed"]["fixed"] == [1, 0]
    for mode in ("test", "refine", "endurance"):
        with pytest.raises(ValueError):
            inputs.deployment([example(0, mode)], choices)
    with pytest.raises(ValueError):
        inputs.deployment(rows[::-1], choices)
    choices["observed"]["choices"]["base"] = [6, 0]
    with pytest.raises(ValueError):
        inputs.deployment(rows, choices)


def test_env_and_designer_rewards(monkeypatch):
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    from nanollm.workshop import rebuild_env as env

    data = [example(0), example(1, complete=True)]
    monkeypatch.setattr(g, "training", lambda *a, **kw: iter(data))
    d = env.RebuildDuel()
    parallel_api_test(d, num_cycles=4)
    for row in data:
        for i, j in np.ndindex(6, 8):
            o, public = d.reset(options={"id": row["id"]})
            for k, v in o.items():
                assert d.observation_space(k).contains(v)
                assert v["feedback"].tolist() == row["feedback"]
                assert set(v) == {"machines", "feedback", "site"}
                assert public[k]["prompt"] == row["prompt"]
            o[env.DESIGNER]["feedback"][:] = 0
            assert o[env.TESTER]["feedback"].tolist() == row["feedback"]
            _, rewards, done, truncated, info = d.step({env.DESIGNER: i, env.TESTER: j})
            assert rewards[env.DESIGNER] == g.matrix(row)[i, j] == -rewards[env.TESTER]
            assert all(done.values()) and not any(truncated.values())
            note = info[env.DESIGNER]
            assert note["installed"] == g.MOVES[g.retained(row)[i]]
            assert note["launches"] == (8 if all(row["feedback"]) else 16)
            assert note["request"] == g.request(row["installation"], note["installed"])
            assert (note["retry_passed"] is None) == all(row["feedback"])
            with pytest.raises(RuntimeError):
                d.step({})
    with pytest.raises(ValueError):
        d.reset(options={"split": "test"})
    d.reset(seed=3)
    for k, v in ((0, 8), (6, 1), (True, 1), (-1, 0), (0, np.bool_(True))):
        with pytest.raises(ValueError):
            d.step({env.DESIGNER: k, env.TESTER: v})


def test_training_reader_requires_verified_inputs(monkeypatch):
    from types import SimpleNamespace

    data = [example(i) for i in range(3)]
    calls = []

    def open_games(path, *, sha256):
        calls.append(("manifest", sha256))

        def batches(table, split):
            calls.append((table, split))
            return [SimpleNamespace(to_pylist=lambda: data)]

        return SimpleNamespace(batches=batches, counts={"games": {"train": len(g.SOURCES)}})

    monkeypatch.setattr(g, "Snapshot", open_games)
    with pytest.raises(ValueError):
        list(g.training(sha256="bad"))
    assert not calls
    token = "a" * 64
    with pytest.raises(ValueError, match="Missing"):
        list(g.training(sha256=token))
    assert calls == [("manifest", token), ("games", "train")]
    data[2] = example(2, site=Installation(**data[0]["installation"]))
    with pytest.raises(ValueError, match="Repeated"):
        list(g.training(sha256=token))
    data[2] = example(2, stage="test")
    with pytest.raises(ValueError):
        list(g.training(sha256=token))
