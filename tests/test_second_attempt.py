"""Check the repeated-build rule, matched references and a complete miniature replay."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from test_repair_dataset import measured_files

from atompile.fetch import atomic_json, digest
from nanollm.rival import game, league, retry
from nanollm.workshop import dataset, one_cut
from nanollm.workshop import second_attempt as study


def probabilities(proposal):
    p = np.zeros((6, 61))
    p[np.arange(6), proposal.values] = 1.0
    return p


def test_only_redirect_duplicates_and_use_current_build():
    a, b = game.openings()[:2]
    dest = study.targets()["trained"]
    hold = retry.toward(b, b, fault=5)
    move = retry.redirect(a, b, hold, dest)
    assert move.fault == 5
    assert move.apply(b) == game.Build(0, 59, 81.6, -5.0, 5)
    assert retry.redirect(a, b, move, b) == move
    assert retry.redirect(a, b, hold, b) == hold
    shifted = replace(b, span=b.span - 0.125)
    undo = retry.toward(b, shifted, fault=0)
    assert retry.redirect(shifted, b, undo, dest).apply(b) == move.apply(b)
    assert retry.redirect(a, b, undo, dest) == undo


def test_nearest_legal_edit_ties_and_register_wrap():
    a = replace(game.openings()[0], clock=15)
    b = replace(a, span=a.span - 0.0625, clock=1)
    move = retry.toward(a, b, fault=1)
    assert move.clock == 2 and move.span == 0
    assert move.apply(a) == replace(a, clock=1)


def test_next_token_respects_prefix_and_collapsed_moves():
    a = game.Build(0, 0, 79.0, -6.9, 0)
    hold = retry.toward(a, a, fault=0)
    p = probabilities(hold)
    p[0, :2] = [0.501, 0.499]
    p[3, :2] = [0.51, 0.49]  # Negative change clips to the previous span.
    p[4, [0, 2]] = [0.6, 0.4]
    p[5, :2] = [0.6, 0.4]
    changed = retry.alternate(a, a, hold, p)
    assert changed == replace(hold, axial=2)
    assert retry.alternate(changed.apply(a), a, hold, p) == replace(hold, clock=1)
    assert retry.alternate(a, a, hold, probabilities(hold)) == hold
    p[3, 2] = np.nan
    with pytest.raises(ValueError, match="distributions"):
        retry.alternate(a, a, hold, p)


@pytest.mark.parametrize("failure", ["wrong_winner", "masked", "sum", "short"])
def test_refuse_invalid_probabilities(failure):
    a = game.openings()[0]
    proposal = retry.toward(a, a, fault=0)
    p = probabilities(proposal)
    if failure == "wrong_winner":
        p[0, :2] = [0.4, 0.6]
    elif failure == "masked":
        p[0, [0, 60]] = [0.9, 0.1]
    elif failure == "sum":
        p[0, 0] = 0.3
    else:
        p = p[:, :-1]
    with pytest.raises(ValueError, match="distributions"):
        retry.alternate(a, a, proposal, p)


def test_grades_reused_and_ties_favor_earlier():
    a, b, c = game.openings()[:3]
    bank = {a: 0.5, b: 0.6, c: 0.6}
    assert study.choose({"x": [a, b, c]}, bank) == ({"x": 1}, {"x": b.program})
    study.record(bank, b, 0.6)
    with pytest.raises(ValueError, match="grades"):
        study.record(bank, b, 0.5)


def test_locked_replay_of_all_conditions(tmp_path, monkeypatch):
    targets = study.targets()
    cfg = study.config()
    root, controls, first, w = measured_files(tmp_path, monkeypatch, control_cycles=2)
    learned = root / "evaluation"
    f = tmp_path / "cut.json"
    atomic_json(f, {"inputs": {"repair-training-selection": first, "repairs-selection": w}})
    for k, v in {
        "CONFIG": f,
        "PIN": digest(f),
        "CONTROL": dataset.SEAL,
        "SEAL": tmp_path / "cut-book.json",
        "EVIDENCE": tmp_path / "cut-records.json.gz",
    }.items():
        monkeypatch.setattr(one_cut, k, v)
    cut = tmp_path / "cut"
    cut.mkdir()
    folder = tmp_path / "extra"
    folder.mkdir()
    saved = tmp_path / "new-book.json"
    with ThreadPoolExecutor(2) as pool:
        inputs = (cut, controls, learned)
        book = one_cut.select(*inputs, pool, 1)
        atomic_json(one_cut.SEAL, book)
        pin = digest(one_cut.SEAL)
        rows = one_cut.play(*inputs, pin, pool, 1)
        league.store(one_cut.EVIDENCE, one_cut.evidence(cut, book, rows, pin))
        cfg["inputs"].update(first=first, cut=pin)
        monkeypatch.setattr(study, "config", lambda: cfg)
        monkeypatch.setattr(study, "targets", lambda: targets)
        chosen = study.select(folder, learned, None, pool, 1)
        atomic_json(saved, chosen)
        sha = digest(saved)
        frozen = study.frozen(saved, sha, folder, learned, None)
        refs = study.references(controls, learned, learned, None, tmp_path / "fixed")
        measured = study.test(folder, frozen, sha, refs, pool, 1)
    doc = study.measure(frozen, sha, measured)
    assert doc["primary"]["delta"] == 0.0
    assert set(doc["panels"]["transfer"]["summaries"]) == set(cfg["methods"])
    archive = tmp_path / "evidence.json.gz"
    league.store(archive, study.evidence(folder, sha, None))
    new = tmp_path / "replay"
    with pytest.raises(ValueError, match="matching archive"):
        study.restore(new, archive, "other", None)
    study.restore(new, archive, sha, None)
    replica = study.frozen(saved, sha, new, learned, None)
    refs = study.references(controls, learned, learned, None, tmp_path / "check")
    outputs = study.test(new, replica, sha, refs)
    assert study.measure(replica, sha, outputs) == doc
    with pytest.raises(ValueError, match="digest"):
        study.frozen(saved, "other", new, learned, None)
    with pytest.raises(ValueError, match="selection"):
        study.simulate(new, 0, "transfer", {}, None, [], None, 1)
