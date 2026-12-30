"""Keep the untreated decision and require a fresh test of every load after preparation."""

from copy import deepcopy
from pathlib import Path

import pytest

from atompile import prepared_gears as g


@pytest.fixture(scope="module")
def trial():
    import sys

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", [str(Path("scripts").resolve()), *sys.path])
        from workshop import prepared_gears as t

        if not t.s.OUT.is_file():
            pytest.skip("Need the original service evidence")
        cfg, info, old, _, baseline, starts = t.inputs()
        yield t, cfg, info, old, baseline, starts


def test_prepare_once(trial):
    t, cfg, _, old, before, starts = trial
    primary = cfg["bodies"]["primary"]
    assert cfg["bodies"] == g.eligible(before)
    assert len(starts) == 4
    assert all(z["max_departure_A"] == z["shift"] == 0.0 for z in starts.values())
    assert starts[primary]["state_sha256"] == cfg["initial_sha256"]["primary"]
    original = before["bodies"][primary]
    assert not original["full"]
    assert sum(bool(r["passed"]) for r in g.cycles(original).values()) == 23
    row = g.cycles(original)["high", "04-"]
    assert row["margin_mdeg"] > 0 and row["back"]["max_A"] > 0.22
    bad = deepcopy(cfg)
    bad["initial_sha256"]["primary"] = "0" * 64
    raw = t.op.archive(t.s.RAW, None, False)
    with pytest.raises(ValueError, match="released"):
        g.origins(bad, before, raw, old["limits"])
    raw["high"][primary]["loads"]["04-"]["record"]["nominal_pN_nm"] = 1265
    with pytest.raises(ValueError, match="preparation"):
        g.origins(cfg, before, raw, old["limits"])


def test_no_moving_the_goalposts(trial):
    _, cfg, _, _, before, _ = trial
    original = before["bodies"][cfg["bodies"]["primary"]]
    same = deepcopy(original)
    assert g.changed(original, same)["prepared"] == 23
    off = same["levels"]["high"]["directions"]
    off["04-"]["passed"] = True
    off["15+"]["passed"] = False
    result = g.changed(original, same)
    assert result["gained"] == [["high", "04-"]]
    assert result["lost"] == [["high", "15+"]]
    assert not result["prepared_full"]
    off["15+"]["passed"] = True
    with pytest.raises(ValueError, match="Contradictory"):
        g.changed(original, same)
    same["full"] = True
    assert g.changed(original, same)["prepared_full"]
    del off["04-"]
    with pytest.raises(ValueError, match="all 24"):
        g.changed(original, same)


def test_untreated_poses_cannot_be_submitted(trial):
    t, cfg, info, old, before, starts = trial
    raw = t.op.archive(t.s.RAW, None, False)
    rows = {k: {w: dict(layer[w], plan=t.PIN) for w in starts} for k, layer in raw.items()}
    with pytest.raises(ValueError, match="Substituted"):
        g.score(cfg, t.PIN, before, starts, info, old["fields"], old["limits"], rows)
    del rows["middle"]
    with pytest.raises(ValueError, match="Missing"):
        g.score(cfg, t.PIN, before, starts, info, old["fields"], old["limits"], rows)


def test_entire_comparison(trial):
    t, cfg, info, old, before, starts = trial
    if not t.OUT.is_file():
        pytest.skip("Waiting for the repeated measurements")
    rows = t.op.archive(t.RAW, None, False)
    result = t.report(cfg, info, old, before, starts, rows)
    assert t.encode(result) == t.OUT.read_bytes()
    assert result["tests"] == 96 and result["preparations"] == 4
    for x in result["results"].values():
        changes = x["changes"]
        assert changes["prepared"] == changes["original"] + len(changes["gained"]) - len(
            changes["lost"]
        )
        assert x["full"] == (changes["prepared"] == 24)
