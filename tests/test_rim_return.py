"""Check the observed energy warning against held and released coordinates separately."""

import json
from pathlib import Path

from atompile.fetch import digest


def read(name):
    return json.loads(Path("reports", name + ".json").read_bytes())


def test_independent_return_decisions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import grade_rim_release as g

    summary = read("rim-recovery")
    assert summary == g.verified(digest(g.sim.PLAN), digest(g.sim.CHECKED))
    audit = read("rim-release-audit")["states"]
    returned = []
    missed = []
    for mode, previous, n, passes, whole in [
        ("direct", "sector-flex", 320, 308, 35),
        ("restarted", "sector-restarts", 96, 91, 9),
    ]:
        data = summary["outcomes"][mode]
        initial = read(previous)["responses"]
        total = good = drawings = 0
        assert data["results"].keys() == initial.keys()
        for uid, steps in data["results"].items():
            key = mode + "." + uid
            if steps is None:
                assert key not in audit and mode == "direct"
                assert data["drawings"][uid] is None
                continue
            assert len(steps) == 8 and audit[key].keys() == steps.keys()
            votes = []
            for step, row in steps.items():
                arc, torque = step.split(".")
                original = initial[uid][arc]["pairs"][str(abs(int(torque)))]
                record = audit[key][step]["audit"]
                displacement = max(r["maximum_A"] for r in record["unloaded"].values())
                delta = record["change_eV"]
                assert row["status"] == "resolved"
                assert row["max_A"] == displacement
                vote = displacement <= 0.01 and abs(delta) <= 1e-5
                assert row["passes"] == [vote] * 3
                # A panel observation, deliberately not part of the scoring rule.
                assert (not vote) == (int(torque) > 0 and abs(original["energy_error"]) > 0.1)
                if vote:
                    returned.append(displacement)
                else:
                    assert 0.016 < -delta < 0.033
                    missed.append(displacement)
                votes.append(vote)
            total += len(votes)
            good += sum(votes)
            drawings += all(votes)
        assert (total, good, drawings) == (n, passes, whole)
        assert data["signs"]["passed"] == [passes] * 3 and data["all_eight"] == [whole] * 3
    assert max(returned) < 4.31e-6 and min(missed) > 0.158
    assert 1.551 < max(missed) < 1.552


def test_do_not_relabel_stiffness_or_pool_restarts():
    d = read("rim-recovery")["outcomes"]
    original, restart = d["direct"], d["restarted"]
    assert (original["complete"], restart["complete"]) == (40, 12)
    assert sum(x is None for x in original["drawings"].values()) == 2
    assert all(
        original["drawings"][key] in (None, vote) for key, vote in restart["drawings"].items()
    )
    assert sum(original["drawings"][k] is not None for k in restart["drawings"]) == 11
    edits = original["edits"]
    assert (edits["attempts"], len(edits["both_arcs"])) == (36, 7)
    assert len(edits["with_parent_and_edit"]) == 6
    assert set(edits["both_arcs"]) - set(edits["with_parent_and_edit"]) == {"fixed.240317.0420.B"}
    assert restart["edits"]["with_parent_and_edit"] == ["updated.240317.0412.A"]
