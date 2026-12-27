"""Check the deliberately informed single-059 control without a model service."""

import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from test_repair_dataset import measured_files

from atompile.fetch import atomic_json, digest
from nanollm.rival import game, league
from nanollm.workshop import dataset
from nanollm.workshop import one_cut as cut


def test_same_mount_accept_only_strict_improvement():
    for b in game.openings():
        new = cut.offer(b)
        assert (new.driver, new.follower) == (0, 59)
        assert new.program[2:] == b.program[2:]
        assert cut.retain(b, 0.6, 0.6) == b
        if new != b:
            assert cut.retain(b, 0.3, 0.4) == new and cut.retain(b, 0.4, 0.3) == b
        else:
            with pytest.raises(ValueError, match="scores"):
                cut.retain(b, 0.3, 0.4)
    bank = {}
    cut.add(bank, b, [1], "old")
    with pytest.raises(ValueError, match="measurements"):
        cut.add(bank, b, [0], "new")


def test_no_untrusted_measurement_paths(tmp_path):
    with pytest.raises(ValueError, match="address"):
        cut.restore(
            tmp_path / "fresh",
            dict(protocol=cut.PIN, selection="lock", extra={"../other.json.gz": {}}),
            "lock",
        )


def test_control_reuses_shared_launches_and_replays_without_new_integrations(tmp_path, monkeypatch):
    root, other, sha, w = measured_files(tmp_path, monkeypatch, control_cycles=2)
    f = tmp_path / "plan.json"
    atomic_json(f, {"inputs": {"repair-training-selection": sha, "repairs-selection": w}})
    monkeypatch.setattr(cut, "CONFIG", f)
    monkeypatch.setattr(cut, "PIN", digest(f))
    monkeypatch.setattr(cut, "CONTROL", dataset.SEAL)
    folder = tmp_path / "cut"
    folder.mkdir()
    seal = tmp_path / "choices.json"
    learned = root / "evaluation"
    with ThreadPoolExecutor(1) as pool:
        draft = cut.select(folder, other, learned, pool, 1)
        atomic_json(seal, draft)
        pinned = digest(seal)
        book = cut.locked(seal, pinned)
        with pytest.raises(ValueError, match="hash"):
            cut.locked(seal, "1" * 64)
        rows = cut.play(folder, other, learned, pinned, pool, 1)
    assert all(v["opening"] == v["conditional"] for v in book["builds"])
    assert sum(v["source"] == "opening" for v in book["builds"]) == 4
    archive = cut.evidence(folder, book, rows, pinned)
    assert archive["extra"]
    raw = tmp_path / "trials.json.gz"
    league.store(raw, archive)
    fresh = tmp_path / "restored"
    cut.restore(fresh, league.restore(raw), pinned)

    def fail(*args):
        pytest.fail("Recovery needs no new measurements")

    monkeypatch.setattr(game, "launch", fail)
    assert cut.select(fresh, other, learned) == draft
    second = cut.play(fresh, other, learned, pinned)
    assert rows == second and cut.evidence(fresh, book, second, pinned) == archive
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    cli = importlib.import_module("workshop.one_cut")
    folder = tmp_path / "repairs"
    pin = dataset.prepare(folder, root, other, sha, w)["dataset"]["sha256"]
    copies = cli.published(tmp_path / "from-tables", folder, pin)
    assert cut.select(fresh, copies["controls"], copies["evaluation"]) == book
    assert cut.play(fresh, copies["controls"], copies["evaluation"], pinned) == rows
    note = cut.study(book, second, pinned, learned)
    assert note["agree"] == {"sft": 6, "league": 6} and note["primary"]["delta"] == 0
    paths = cli.differences(book, second, note, learned)
    assert paths["disagreements"] == {"league": [], "sft": []}
    assert paths["coarse"]["league"]["eligible"] == 4
    assert paths["coarse"]["league"]["helpful"] == 0
    note["panels"]["same"]["contrasts"]["league-conditional"]["grade"]["delta"] = 0.2
    with pytest.raises(ValueError, match="mean difference"):
        cli.differences(book, second, note, learned)
    with pytest.raises(ValueError, match="Incomplete"):
        league.store(fresh / "extra.json.gz", {})
        cut.evidence(fresh, book, second, pinned)


def test_second_half_difference_uses_reset_slot_and_absolute_index(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    cli = importlib.import_module("workshop.one_cut")
    b = game.openings()[0]
    x, y = b.program, cut.offer(b).program
    assert x != y
    before = dict(code="005000000000000000", diagnosis=5, build=x)
    after = dict(code="005000059000000000", diagnosis=5, build=y)
    change = dict(turns=[after, after], choice=1, scores=[0, 0.6, 0.6], build=y)
    hold = dict(turns=[before, before], choice=0, scores=[0, 0, 0], build=x)
    session = dict(index=96, opening=x, arms=dict(base=hold, sft=change, league=change))
    origin = dict(models={}, builds=[dict(opening=x, reset=x, sft=y, league=y)])
    monkeypatch.setattr(cut, "inputs", lambda: ({}, None, None))
    monkeypatch.setattr(cli.reset_test, "locked", lambda *args: origin)
    monkeypatch.setattr(
        cli.reset_test, "selection", lambda *args: (origin, [dict(records=[session])])
    )
    book = dict(builds=[None] * 96 + [dict(opening=x, fixed=y, conditional=y, grades=[0, 0.6])])

    def trials(v):
        return [dict(credit=v)] * 4

    def panel(root, pin, i, label, deployed):
        assert (root, pin, i) == ("new", "pin", 96) and deployed["base"] == x
        return dict(results=dict(base=trials(0.1)))

    monkeypatch.setattr(cli.assess, "panel", panel)
    rows = {(96, "transfer"): ("new", trials(0.1), trials(0.3))}
    comparisons = {
        k + "-conditional": dict(grade=dict(delta=v))
        for k, v in (("sft", 0), ("league", 0), ("reset", -0.2))
    }
    doc = dict(
        first=96,
        stop=97,
        selection="rule",
        agree=dict(sft=1, league=1, reset=0),
        panels={"transfer": dict(contrasts=comparisons)},
    )
    data = cli.differences(book, rows, doc, None, reset="new", reset_sha="pin")
    assert data["coarse"]["reset"] == dict(eligible=1, offered=0, helpful=1, offered_helpful=0)
    assert data["coarse"]["league"]["offered_helpful"] == 1
    (diff,) = data["disagreements"]["reset"]
    assert diff["index"] == 96 and diff["codes"] == [before["code"]] * 2
    assert diff["transfer"] == dict(model=0.1, rule=0.3)
