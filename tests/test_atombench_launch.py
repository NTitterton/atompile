import gzip

import pytest

from atombench import files
from atombench import launch as game
from atompile import launch_repair as original
from atompile import launch_results as grade
from atompile.motion_search import Outcome


def outcome(value, reserve=0):
    return Outcome(value, reserve, "a" * 64)


def test_every_cut_and_every_bit_agree_with_launch_screen():
    word = "0132200103011013"
    assert game.edits(word) == original.edits(word)[1:]
    for i in range(128):
        result = outcome(1 << i)
        text = original.prompt(word, result)
        assert game.instruction(word, result.passed, training=True) == text
        model = game.instruction(word, result.passed)
        assert text.rsplit("\n", 1)[0] == model.rsplit("\n", 1)[0]
        assert "integer from 0 to 47" in model
    assert game.normalize({"move": 47}, {"id": "a"}) == {"id": "a", "move": 47}
    with pytest.raises(ValueError):
        game.edits("3" * 15 + "4")


def test_tied_repair_and_accepted_losses():
    word = "0123" * 4
    before = outcome(3)
    # Both moves gain one, but the first loses opening 0 in condition 0.
    options = [outcome(14), outcome(7, 1), outcome(7)] + [outcome(0)] * 45
    panel = [before, *options]
    assert (
        game.best(before.passed, [(r.passed, r.reserve) for r in options])
        == original.teacher(panel)
        == 1
    )
    refs = grade.trials(word, panel, dict.fromkeys(grade.c.SINGLE, 0))
    matrix = [[(r.passed, r.reserve) for r in options]]
    starts = [("a", word, before.passed)]
    ours = game.evaluate(starts, matrix, [0])
    assert ours["accepted_losses"] == 1 and ours["accepted_new"] == 2
    assert ours["accepted_by_type"] == [-1, 0, 1, 1, 0, 0, 0, 0]
    assert grade.totals([refs], ["base"]).items() <= ours.items()
    for i in (None, 3):
        record = game.evaluate(starts, matrix, [i])
        assert record["accepted_by_type"] == [0] * 8
        assert record["gain"] == 0 and record["fraction_of_available"] == 0
        assert record["raw"] == (0 if i is None else -2)
        assert record["valid"] == int(i is not None)
        assert not record["same"]
    assert game.evaluate(starts * 2, matrix * 2, [0, None])["mean"] == 0.5
    for i in (-1, True, 2.0, "0", 48):
        with pytest.raises(ValueError):
            game.evaluate(starts, matrix, [i])


def encode(groups):
    body = files.encode(groups)
    tape = gzip.compress(body, mtime=0)
    return dict(archive=files.digest(tape), payload=files.digest(body)), tape


def test_omits_all_examples_and_rejects_mask_or_order_changes():
    words = [f"{i:016b}" for i in range(128)]
    plan = dict(train=[], test=words, example=["2" * 16] * 16)
    raw = [[w, outcome(i).pack()] for i, w in enumerate(words)]
    groups = [[] for _ in range(64)] + [raw[i : i + 8] for i in range(0, 128, 8)] + [[None] * 8] * 2
    report, tape = encode(groups)
    prompts = [original.prompt(w, outcome(i)) for i, w in enumerate(words)]
    report["prompts"] = {"test": original.stamp(prompts)}
    starts = game.inventory(plan, report, tape)
    assert len(starts) == len(game.prepare(starts)) == 128
    assert starts[-1] == ("launch.127", words[-1], 127)
    with pytest.raises(ValueError, match="archive"):
        game.inventory(plan, report, tape + b"x")
    rows = [[v, outcome(i).pack()] for i, w in enumerate(words) for v in game.edits(w)]
    panels = [rows[i : i + 384] for i in range(0, len(rows), 384)] + [[None] * 384] * 2
    assert game.measurements(starts, *encode(panels)) == [[(i, 0)] * 48 for i in range(128)]
    panels[0][1], panels[0][0] = panels[0][0], panels[0][1]
    with pytest.raises(ValueError, match="order"):
        game.measurements(starts, *encode(panels))
    plan["test"].reverse()
    with pytest.raises(ValueError, match="order"):
        game.inventory(plan, report, tape)
    for r in (["0", "0", "0"], ["0" * 32, "f" * 32, "4" * 64], ["0" * 32, "0" * 32, "A" * 64]):
        with pytest.raises(ValueError):
            game._mask("1", ["1", r])


def test_independent_comparison():
    starts = [0, 25, (1 << 128) - 1, 1 << 127, 0x0700FF01]
    for a in starts:
        for b in starts:
            assert game.breakdown(a, b) == grade.compare(a, b)


def test_published_initial_observations_rebuild_the_text_packet():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "reports"
    plan = (root / "launch-repair-plan.json").read_bytes()
    data = (root / "launch-training.json").read_bytes()
    assert files.digest(plan) == game.PLAN
    assert files.digest(data) == "7296c87b2a8ef0e8e28c98c6336a71740839980a667ea3e6046a3c857677a973"
    starts = game.inventory(
        json.loads(plan), json.loads(data), (root / "launch-training.json.gz").read_bytes()
    )
    packet = game.transfer.lines(game.prepare(starts))
    assert len(packet) == 107136 and files.digest(packet) == game.PACKET
    assert len(packet.splitlines()) == 128
    assert sum(bits.bit_count() for _, _, bits in starts) == 13472
    assert files.digest(game.transfer.lines(game.prepare(starts[::-1]))) != game.PACKET
