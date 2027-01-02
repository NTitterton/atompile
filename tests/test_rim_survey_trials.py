"""Exercise both traversals, earlier controls, and grade ties on the registered panel."""

from __future__ import annotations

import numpy as np
import pytest

from nanollm.workshop import rim_survey as tool

s, runner = tool.f, tool.runner
REF = s.REF
CFG = s.CFG


def sample():
    cfg = s.settings()
    _, coarse, old = s.inputs(cfg)
    plan = s.schedule()
    data = {REF: {name: r.pack() for name, r in old[REF].items()}}
    empty = s.score.Result((0,) * 5, np.zeros((0, 3), dtype=np.int64), "c" * 64)
    blank = dict.fromkeys(s.FINE, empty.pack())
    for name in plan["measure"][1:]:
        data[name] = blank
    return cfg, coarse, old, plan, data


def test_a_better_winner_requires_a_strict_count_increase():
    cfg, coarse, old, plan, data = sample()

    def run():
        return s.grade(cfg, plan, coarse, s.merged(plan, data, old))

    basic = run()
    assert basic["excess"] == 0 and not basic["primary"] and not basic["leader_changed"]
    a = plan["order"]["double"][-1]

    def hit(n):
        mask = (1 << n) - 1
        row = s.score.Result((mask,) * 5, np.full((n, 3), 2, dtype=np.int64), "d" * 64)
        data[a] = dict.fromkeys(s.FINE, row.pack())

    hit(82)
    tied = run()
    assert tied["leader_changed"] and not tied["primary"]
    hit(83)
    won = run()
    assert won["primary"] and won["strict_outside"] == won["excess"] == 1
    assert won["ranks"][a] == dict(coarse=1080, fine=1)
    assert won["limits"]["768"] != a and won["limits"]["1080"] == a


def test_mixed_panels_are_detected():
    cfg, coarse, old, plan, data = sample()
    with pytest.raises(ValueError):
        s.merged(plan, data | {REF: {}}, old)
    with pytest.raises(ValueError):
        s.merged(plan, data | {REF: data[plan["measure"][1]]}, old)
    bad = cfg["previous"]["learned"]
    with pytest.raises(ValueError):
        s.merged(plan, data | {bad: data[REF]}, old)
    with pytest.raises(ValueError):
        s.grade(cfg, plan, {}, old)
    data.pop(REF)
    with pytest.raises(ValueError):
        s.merged(plan, data, old)


def test_inventory_reversal_resume_and_archive(tmp_path, monkeypatch):
    cfg, _, _, plan, data = sample()
    words = [REF, *plan["measure"][1:4]]
    root = tmp_path / "runs"
    fields = tmp_path / "fields"
    dummy = "a" * 64
    trace = []
    monkeypatch.setattr(
        s, "locked", lambda pin: {"measure": words, "known": [REF], "launches": len(words) * 1280}
    )
    probe = dict(
        plan=dummy,
        study="f" * 64,
        protocol=s.PIN,
        runner=tool.FIRST_RUNNER,
        prior={"selection": dummy},
    )
    monkeypatch.setattr(tool, "source", lambda pin: probe.copy())
    monkeypatch.setattr(tool.search.x, "reduce_fields", lambda *a: None)
    monkeypatch.setattr(tool.search.x, "params", lambda w, rebuild: w)
    monkeypatch.setattr(runner.f, "fields", lambda x: None)
    monkeypatch.setattr(tool.search.m.f, "budget", lambda *a: None)

    def trial(w, table, params, reverse):
        assert params == w
        trace.append((w, reverse))
        return data[w]

    monkeypatch.setattr(runner, "evaluate", trial)
    for stage in ("measure", "measure", "repeat", "repeat"):
        tool.run(stage, dummy, root, fields, 1, 2)
    assert trace == [(w, False) for w in words] + [(w, True) for w in words[::-1]]
    assert tool.fine.collect(root, words, tool.source(dummy)) == {w: data[w] for w in words}
    monkeypatch.setattr(s, "REPORT", tmp_path / "note.json")
    monkeypatch.setattr(s, "RAW", tmp_path / "note.json.gz")
    monkeypatch.setattr(
        s, "rebuild", lambda plan, data: dict(nominations={}, excess=0, prior=cfg["previous"])
    )
    monkeypatch.setattr(s, "read", lambda *a, **kwargs: None)
    probe["runner"] = "c" * 64
    tool.archive("record", dummy, root, 2)
    doc = s.d.read(s.REPORT, tool.digest(s.REPORT))
    assert doc["prior"] == cfg["previous"] and doc["transfer"] == probe["prior"]
    assert doc["runner"] == tool.FIRST_RUNNER and doc["writer"] == probe["runner"]
    s.REPORT.unlink()
    before = s.RAW.stat().st_mtime_ns
    for phase in ("record", "verify", "check"):
        tool.archive(phase, dummy, root, 2)
    assert s.RAW.stat().st_mtime_ns == before
    with pytest.raises(ValueError):
        tool.archive("record", dummy, root, 2)
    s.REPORT.unlink()
    s.RAW.write_bytes(tool.gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="Changed archive"):
        tool.archive("record", dummy, root, 2)
    probe["runner"] = "e" * 64
    monkeypatch.setattr(tool, "FIRST_RUNNER", "b" * 64)
    with pytest.raises(ValueError):
        tool.archive("record", dummy, root, 2)
    (root / "measure" / "extra.json").write_text("{}")
    with pytest.raises(ValueError):
        tool.fine.collect(root, words, tool.source(dummy))


@pytest.mark.parametrize(
    "mode,workers", [("repeat", 0), ("both", 1), ("measure", True), ("measure", 20)]
)
def test_worker_limits(tmp_path, mode, workers):
    with pytest.raises(ValueError):
        tool.run(mode, "0" * 64, tmp_path, tmp_path / "other", workers, 2)
