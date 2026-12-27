from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm.gears.tournament import save
from nanollm.rival import game, repair
from nanollm.workshop import credit
from nanollm.workshop import credit_test as ct


def test_codes_round_trip_and_do_not_name_original_players():
    assert dict(base="random", sft="gain", league="preference") == ct.SLOTS
    original = dict(base=1, sft=2, league=3)
    record = ct.named(original)
    assert record == dict(random=1, gain=2, preference=3)
    assert ct.slot_builds(dict(record, opening=4)) == dict(original, opening=4)
    with pytest.raises(ValueError):
        ct.slot_builds(dict(record, base=3, opening=4))


def test_intersections_have_to_agree():
    start, other, *_ = game.openings()
    entries = [
        (dict(results=dict(a=[1], b=[3])), dict(a=start.program, b=other.program)),
        (dict(results=dict(test=[1])), dict(test=start.program)),
    ]
    ct.agree(entries)
    entries[1][0]["results"]["test"] = [0]
    with pytest.raises(ValueError, match="disagree"):
        ct.agree(entries)


def test_locked_trials_match_the_start_and_arm_map(tmp_path):
    book = dict(
        protocol=credit.PIN,
        source=digest(Path(ct.__file__)),
        models=dict(protocol=credit.PIN, slots=ct.SLOTS),
        builds=[
            dict(
                opening=repair.assignment(i)[0].program,
                **{k: game.openings()[1].program for k in credit.NAMES},
            )
            for i in range(96)
        ],
    )
    path = tmp_path / "fixed.json"
    save(path, book)
    assert ct.locked(path, digest(path)) == book
    with pytest.raises(ValueError, match="digest"):
        ct.locked(path, "0" * 64)
    book["builds"][0]["opening"] = book["builds"][1]["opening"]
    changed = tmp_path / "changed.json"
    save(changed, book)
    with pytest.raises(ValueError, match="initial"):
        ct.locked(changed, digest(changed))
