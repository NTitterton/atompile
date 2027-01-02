"""Exercise the full coarse wheel inventory and the control boundary."""

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.workshop import shuffled_gears as engine

a = engine.scoring
s, d = a.s, a.d


def questions():
    if not s.PLAN.is_file():
        pytest.skip("Needs the frozen shuffled questions")
    return s.fresh(digest(s.PLAN))


def test_roster():
    drafts = questions()
    wheels = a.roster(drafts)
    assert len(wheels) == 7681 and wheels[0] == d.REFERENCE
    assert len(set(map(s.r.e.cycle, wheels))) == 7681
    invalid = [drafts[0], drafts[-1], *drafts[2:]]
    for rows in (drafts[:-1], invalid, list(reversed(drafts))):
        with pytest.raises(ValueError):
            a.roster(rows)
    assert engine.mode == "coarse"
    parts = engine.engine.batches(engine.mode, wheels)
    assert len(parts) == 61 and len(parts[-1]) == 1


def test_counts_exclude_control():
    drafts = questions()
    wheels = a.roster(drafts)
    num = a.grid.score
    z = num.Result((0,) * 5, np.empty((0, 3), np.int64), "0" * 64)
    yes = num.Result((1,) * 5, np.asarray([[100, 10, 9]], np.int64), "a" * 64)
    data = {k: {"20fs": z.pack()} for k in wheels}
    data[wheels[0]] = data[wheels[1]] = {"20fs": yes.pack()}
    summary, rows = a.panel(data, drafts)
    assert summary["robust"] == 1 and summary["all_wheels"]["robust"] == 2
    assert d.REFERENCE not in rows and summary["launches"] == 4915200
    assert summary["starts"] == 983040
    del data[d.REFERENCE]
    with pytest.raises(ValueError):
        a.panel(data, drafts)


def test_resume_uses_frozen_picks(monkeypatch, tmp_path):
    def missing(pin):
        raise ValueError("No locked decisions")

    monkeypatch.setattr(a.voting, "locked", missing)
    with pytest.raises(ValueError, match="locked"):
        engine.measure("measure", "0" * 64, tmp_path, tmp_path / "fields", 2, 10.0)
    assert not list(tmp_path.iterdir())


def test_archived_motion():
    if not s.GEARS.exists():
        pytest.skip("Requires both motion traversals")
    pin = digest(s.PRED)
    doc, forms, rows = a.read(digest(s.GEARS), pin, d.read(s.PRED, pin))
    assert len(forms) == 480 and len(rows) == 7680
    assert doc["summary"]["all_wheels"]["launches"] == 4915840
