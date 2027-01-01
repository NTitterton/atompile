"""Exercise the standalone comparison with small examples and published panels."""

import json
from pathlib import Path

import pytest

from atombench import files, launch
from atompile import event_results as results
from scripts.workshop import model_board as board


def test_initial_and_final_starts():
    a = (1 << 127) | 2
    second = (1 << 90) | 1
    row = board.drawing("3" * 16, "i", a, [0] * 47 + [second], [47, 0] * 7)
    assert row["initial"] == "8" + "0" * 30 + "2"
    assert row["final"] == {"0": "0" * 32, "47": f"{second:032x}"}
    assert list(row["final"]) == ["0", "47"]
    assert row["choices"] == [47, 0] * 7
    assert launch.edits(row["word"])[47] == "3" * 15 + "2"


@pytest.mark.parametrize("invalid", [None, -1, True, 1 << 128, 5.0])
def test_bounds(invalid):
    with pytest.raises(ValueError, match="bit set"):
        board.drawing("1" * 16, "i", invalid, [0] * 48, [0] * 14)
    with pytest.raises(ValueError, match="bit set"):
        board.drawing("1" * 16, "i", 0, [0] * 47 + [invalid], [0] * 14)


@pytest.mark.parametrize("moves", [[1] * 13, [True] * 14, [48] * 14, [1.0] * 14, [-1] * 14])
def test_invalid_move(moves):
    with pytest.raises(ValueError):
        board.drawing("1" * 16, "i", 3, [0] * 48, moves)


def test_scale_and_direction():
    assert len(results.questions.EVENTS) == 9
    for group, spec in results.questions.EVENTS.items():
        key, unit, higher = results.METRICS[group]
        target = {key: 0, "invalid": 0}
        raw = {"issues": {}, "invalid": 0}
        if group == "preserve":
            raw["score"] = target
        elif group.startswith("torque"):
            raw["result"] = target
        else:
            raw.update(target)
        roster = {p: dict(grade=raw, sha256="9" * 64) for p in results.players(group)}
        item = dict(players=roster, prompts=spec.count, field=spec.field)
        section = board.summaries(group, item)
        assert section["metric"] == key and section["scale"] == unit
        assert (group != "sign_forecast") == higher == section["higher"]
        assert len(section["rows"]) == 14
        assert [r[0] for r in section["rows"]] == list(roster)
        assert section["rows"][12][0] == results.LEAGUE
        assert section["groups"] == results.questions.grouping(group, spec.count - 1)[0] + 1
        roster.pop(results.BASE)
        with pytest.raises(ValueError, match="Incomplete"):
            board.summaries(group, item)


def test_escaped_and_repeatable(tmp_path):
    s = "</script><s> & x"
    package = {"report": "8" * 64, "panels": {}, "primary": {"check": s}}
    a, b = board.render(package)
    assert s.encode() not in a
    content = a.split(b'<script type="application/json" id="source">', 1)[1].split(b"</script>", 1)[
        0
    ]
    assert json.loads(content)["primary"]["check"] == s
    assert json.loads(b)["packed"] == files.digest(content)
    assert json.loads(b)["page"] == files.digest(a)
    first, second = tmp_path / "models.html", tmp_path / "receipt.json"
    board.save(first, second, (a, b), True)
    board.save(first, second, board.render(package), False)
    with pytest.raises(ValueError, match="fresh"):
        board.save(first, second, (a, b), True)
    with pytest.raises(ValueError, match="separate"):
        board.save(first, first, (a, b), False)
    first.write_bytes(a + b" ")
    with pytest.raises(ValueError, match="Different"):
        board.save(first, second, (a, b), False)


def test_originals():
    assert board.TEMPLATE.read_bytes().count(board.MARK) == 1
    assert board.digest(board.NOTICE) == board.CREDIT
    assert launch.CONDITIONS[0] == "speed moving +"
    assert launch.CONDITIONS[7] == "torque rest -"


def test_public_comparison():
    if not board.REPORT.is_file() and not board.PAGE.is_file():
        pytest.skip("The two comparison outputs have not been published")
    ref = json.loads(board.REPORT.read_bytes())
    raw = board.PAGE.read_bytes()
    assert not board.PAGE.is_symlink() and not board.REPORT.is_symlink()
    assert board.digest(board.grade.SCORE) == ref["report"]
    assert (ref["prompts"], ref["scores"], ref["drafts"]) == (9024, 126, 4096)
    assert ref["page"] == files.digest(raw)
    assert ref["builder"] == board.digest(Path(board.__file__))
    data = json.loads(
        raw.split(b'<script type="application/json" id="source">', 1)[1].split(b"</script>", 1)[0]
    )
    assert not data.get("fixture") and data["primary"] == ref["primary"]
    assert data.pop("notice") == board.NOTICE.read_text()
    assert board.render(data) == (raw, board.REPORT.read_bytes())
    official = json.loads(board.grade.SCORE.read_bytes())
    for group, spec in results.questions.EVENTS.items():
        parent = official["events"][spec.event]
        table = data["panels"][group]
        top = board.summaries(group, parent)
        assert top == {k: v for k, v in table.items() if k != "drafts"}
        if group not in results.DESIGN:
            assert "drafts" not in table
            continue
        votes = [[] for _ in top["rows"]]
        for row in table["drafts"]:
            assert set(map(str, row["choices"])) == row["final"].keys()
            before = results.mask(row["initial"])
            for i, k in enumerate(row["choices"]):
                after = results.mask(row["final"][str(k)])
                votes[i].append(after != before and before | after == after)
        assert len(table["drafts"]) == 2048
        assert [sum(v) for v in votes] == [x[1] for x in top["rows"]]
