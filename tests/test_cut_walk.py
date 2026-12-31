"""Cut Walk should expose measurements only on the visited route."""

import json
from copy import deepcopy

import pytest

from examples.benchmark import cut_walk as game


@pytest.fixture
def board():
    return game.catalog()


def test_catalog(board, monkeypatch, tmp_path, capsys):
    calls = []
    read = game.read

    def checked(name, pin):
        calls.append(name)
        assert name in game.PINS
        return read(name, pin)

    monkeypatch.setattr(game, "read", checked)
    out = tmp_path / "public"
    game.main(["catalog", str(out)])
    assert set(calls) == set(game.PINS)
    doc = json.loads(capsys.readouterr().out)
    assert doc["catalog.json"] == "a6c4c46500f5dc7cf939cdfad3b7af3c15421b3dd593a7d923a482b6a50338f5"
    assert json.loads((out / "catalog.json").read_bytes()) == board
    assert set(doc) == {"catalog.json", "Diamond_Machine_Parts.LICENSE"}
    assert all(
        set(r) == {"group", "paths", "estimate_udeg", "neighbors"} for r in board["gears"].values()
    )
    game.main(["observe", "one-02", "--bits", "01011010"])
    state = json.loads(capsys.readouterr().out)
    assert state["best"] == 4 and len(state["actions"]) == 4
    assert set(calls) == set(game.PINS)


def test_reject_reassigned():
    docs = [game.read(k, v) for k, v in game.PINS.items()]
    one = docs[-1]["evaluation"][0]
    name = one["name"]
    bad = deepcopy(docs)
    bad[0]["jobs"][name]["nominated"] = True
    with pytest.raises(ValueError, match="distinct"):
        game.build(*bad)
    one["target"] = False
    with pytest.raises(ValueError, match="drawing"):
        game.build(*docs)


def test_every_move_has_a_reverse(board):
    gears = board["gears"]
    for k, v in gears.items():
        for j in v["neighbors"]:
            assert k in gears[j]["neighbors"] and v["group"] == gears[j]["group"]
            assert len(set(v["paths"]) ^ set(gears[j]["paths"])) == 2
    assert sum(len(v["neighbors"]) for v in gears.values()) == 2054


def test_observation_independence(board):
    route = ["one-02"]
    original = deepcopy(board)
    state = game.turn(board, route, ["01010000"])
    action = state["actions"][0]
    assert action["restore"] == 2 and action["cut"] == 3
    assert all("passes" not in q for q in state["actions"])
    action["estimate_udeg"][0] = 5
    state["history"][0]["paths"].clear()
    assert original == board
    with pytest.raises(ValueError, match="reading"):
        game.turn(board, route, [])
    for bits in ("0" * 7, "0" * 9, 0, "F" * 8, "٠" * 8):
        with pytest.raises(ValueError, match="pass bits"):
            game.turn(board, route, [bits])


def test_trap(board):
    path = ["four-06-09-17-18", "four-06-11-17-18", "four-06-09-11-17"]
    got = game.turn(board, path, ["10000000", "00000000", "11110000"])
    assert got["remaining"] == 1 and got["terminal"] and got["actions"] == []
    assert got["best"] == 4


def test_no_revisits_or_jumps(board):
    for path in (
        ["one-15"],
        ["one-02", "one-03", "one-02"],
        [],
        [False],
        ["one-02", "two-00-02"],
        ["three-00-02-03", "three-00-05-08"],
        ["one-02", "one-03", "one-08", "one-12", "one-17"],
    ):
        with pytest.raises(ValueError):
            game.legal(board, path)


def test_synthetic_episode(board):
    answers = {k: "11000000" for k in board["gears"]}
    answers["one-08"] = "11111111"
    record = game.episode(board, answers, game.spring)
    routes = game.responses(board, record)
    graded = game.score(board, answers, record)
    assert len(routes) == game.N and graded["four"]["by_budget"] == [2 * 79] * 4
    assert graded["one"]["initial"] == 16 and graded["one"]["complete"] >= 1
    rows = [json.loads(r) for r in record.splitlines()]
    assert game.score(board, answers, game.transfer.lines(reversed(rows))) == graded
    for change in (dict(moves=[]), dict(moves=[rows[0]["start"]]), dict(extra=1)):
        altered = [rows[0] | change, *rows[1:]]
        with pytest.raises(ValueError):
            game.responses(board, game.transfer.lines(altered))
    for invalid in (record + record, game.transfer.lines(rows[1:]), b"\n", b"x" * 1000001):
        with pytest.raises(ValueError):
            game.responses(board, invalid)


def test_actor_gets_only_visited_results(board):
    answers = {k: "00000100" for k in board["gears"]}

    def actor(request):
        assert all(q["passes"] == "00000100" for q in request["history"])
        assert len(request["history"]) + request["remaining"] == 4
        return request["actions"][0]["gear"]

    assert len(game.play(board, answers, "one-02", actor)["moves"]) == 3
    with pytest.raises(ValueError, match="unavailable"):
        game.play(board, answers, "one-02", lambda state: "one-02")
