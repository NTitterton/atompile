"""The three trained policies see just the second half of the request stream."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_repair_comparison import generations
from test_repair_release import abort, model

from atompile.fetch import digest
from nanollm.gears.tournament import save
from nanollm.rival import game, repair, repair_results
from nanollm.workshop import assess, episodes
from nanollm.workshop import reset_test as reset


def test_disjoint_evaluation_and_names():
    first = sum(list(assess.batches()), [])
    second = sum(list(reset.batches()), [])
    assert first + second == list(range(192))
    assert len(second) == 96 and first[0] == 0 and second[0] == 96
    assert reset.named({"base": 3, "sft": 2, "league": 1}) == {"reset": 3, "sft": 2, "league": 1}
    with pytest.raises(ValueError):
        reset.slots({"base": 3, "opening": 0, "sft": 2, "league": 1})


def example(tmp_path, monkeypatch):
    p = copy.deepcopy(repair.plan())
    p["sessions"]["per_opening"] = 2
    monkeypatch.setattr(repair, "plan", lambda: p)
    a = copy.deepcopy(assess.cfg())
    a.update(sessions=6, resamples=16)
    monkeypatch.setattr(assess, "cfg", lambda: a)
    spec = copy.deepcopy(episodes.settings())
    spec["evaluation"].update(first=6, stop=12)
    monkeypatch.setattr(episodes, "settings", lambda: spec)
    monkeypatch.setattr(game, "launch", abort)
    origin = dict(
        protocol=episodes.PIN,
        slots=reset.SLOTS,
        reference=dict(updates=spec["inputs"]["repair-league"]),
    )
    gear = tmp_path / "live"
    other = tmp_path / "other"
    path = tmp_path / "chosen.json"
    control = tmp_path / "ctrl.json"
    with ThreadPoolExecutor(2) as pool:
        for i in range(12):
            repair.session(other, i, pool, model)
        pin = repair_results.seal(other, control, verify=False)
        spec["inputs"]["repairs-selection"] = pin
        assert list(reset.batches()) == [list(range(6, 12))]
        assess.repairs(gear, list(range(6, 12)), origin, pool, generations)
        book, _ = reset.selection(gear, origin)
        save(path, book)
        sha = digest(path)
        with pytest.raises(ValueError, match="hash"):
            reset.run_panel(gear, path, "0" * 64, pool, 1)
        reset.run_panel(gear, path, sha, pool, 1)
    repair_results.test(other, control, pin, reset.sessions(), 2, verify=False, reserve=1)
    return gear, origin, path, sha, other, control, pin


def test_reference_indices_are_absolute(tmp_path, monkeypatch):
    args = example(tmp_path, monkeypatch)
    root, _, path, sha, *_ = args
    assert not (root / "same/session-000").exists()
    assert (root / "transfer/session-006").is_dir()
    monkeypatch.setattr(game, "launch", lambda *_: pytest.fail("Analysis must be read-only"))
    reset.run_panel(root, path, sha)
    report = reset.measure(*args)
    assert report["indices"] == list(range(6, 12))
    assert set(report["decisions"]) == {"reset", "league", "sft"}
    assert report["primary"]["interval"] == [0, 0]
    assert report["analysis"]["same"]["counts"]["launches"] == 24
    assert report["decisions"]["league"]["cuts"] == {"000059": 12}
    assert report["decisions"]["reset"]["cuts"] == {"000000": 12}
    book = reset.locked(path, sha)
    book["indices"][0] = 0
    bad = tmp_path / "bad.json"
    save(bad, book)
    with pytest.raises(ValueError, match="indices"):
        reset.locked(bad, digest(bad))
