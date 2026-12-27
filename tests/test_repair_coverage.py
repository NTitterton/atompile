"""Keep repeated observations, paired installations and relabeled examples separate."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("repair_coverage")


def test_physical_and_text_overlap_are_different(audit):
    b = dict.fromkeys(audit.BUILD, 0)
    stress = dict.fromkeys(audit.CONDITIONS, 0)
    source = audit.obs(b, stress, "same")
    moved = audit.obs(dict(b, axial=0.01), stress, "same")
    blind = audit.obs(b, stress, None)
    known = audit.count([moved, blind, blind], [source])
    assert known["distinct"]["cuts"] == 1
    assert known["distinct"]["build"] == 2
    assert known["rows_seen"]["case"] == 2
    assert known["rows_seen"]["prompt"] == 1
    assert audit.count([blind, blind])["distinct"]["prompt"] == 0


def test_observations_linked_to_the_original_round(audit, monkeypatch):
    b = dict.fromkeys(audit.BUILD, 0)
    s = dict.fromkeys(audit.CONDITIONS, 0)

    def row(k):
        return dict(id=k, parent=b, installation=s, prompt=k, input=k)

    orig = [row(f"league.{i}") for i in range(24)]
    copy = [dict(r, id=f"reset.{i}", shared_id=r["id"]) for i, r in enumerate(orig)]
    new = [dict(row("reset.24"), shared_id=None)]
    tables = {
        ("rivals", "decisions", "train"): [row("r1")],
        ("rivals", "decisions", "validation"): [row("r2")],
        ("repairs", "decisions", "train"): orig,
        ("repair-episodes", "decisions", "train"): copy + new,
        ("edit-credit", "supervision", "train"): [row("r1")],
        ("edit-credit", "preferences", "train"): [dict(v) for v in orig],
    }
    db = {k: k for k in audit.RELEASES}
    monkeypatch.setattr(audit, "rows", lambda k, t, p, c: tables[k, t, p])
    groups = audit.training(db)
    assert len(groups["league"]) == 24
    assert len(groups["episodes"]) == 1
    copy[0]["prompt"] = "oops"
    with pytest.raises(ValueError, match="Shared episode"):
        audit.training(db)
    copy[0]["prompt"] = "league.0"
    tables["edit-credit", "preferences", "train"][0]["id"] = "bad"
    with pytest.raises(ValueError, match="relabeling"):
        audit.training(db)


def test_second_attempt_repeats_the_observation(audit, monkeypatch):
    b = dict.fromkeys(audit.BUILD, 0)
    stress = dict.fromkeys(audit.CONDITIONS, 0)
    tables = {}
    for source, policy, start in (
        ("repairs", "league", 0),
        ("edit-credit", "gain", 0),
        ("repair-episodes", "league", 96),
    ):
        games = []
        edits = []
        for n in range(start, start + 96):
            key = f"{policy}.{n}"
            row = dict(id=key, policy=policy)
            games.append(dict(row, index=n, opening=b, installation=dict(stress, span=n)))
            for step in (1, 2):
                edits.append(
                    dict(
                        row,
                        candidate=step,
                        before=b,
                        after=b,
                        prompt=f"text {n}",
                        retained=False,
                        code="0" * 18,
                    )
                )
        tables[source, "sessions"] = games
        tables[source, "edits"] = edits
    monkeypatch.setattr(audit, "rows", lambda k, t, p, c: tables[k, t])
    db = {k: k for k in audit.RELEASES}
    req, _, info = audit.sessions(db)
    assert len(req) == 192
    assert info["gain.first"]["repeated_prompt"] == 96
    assert info["league.second"]["new_second_build"] == 0
    tables["repairs", "edits"][1]["before"] = dict(b, clock=1)
    with pytest.raises(ValueError, match="Unlinked"):
        audit.sessions(db)
    tables["repairs", "edits"][1]["before"] = b
    tables["edit-credit", "sessions"][1]["opening"] = dict(b, clock=5)
    with pytest.raises(ValueError, match="paired"):
        audit.sessions(db)
