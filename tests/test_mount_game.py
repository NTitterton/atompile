import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import mount_game as game

CONFIG = Path(__file__).resolve().parents[1] / "configs/mount-game.json"


def test_scoring_and_game_bounds():
    failed = dict(admissible=False, delivery_fraction=0.9)
    valid = dict(status="completed", delivery_fraction=0.5, accurate=True, admissible=True)
    assert game.credit(failed) == 0.0
    assert game.credit(valid) == 0.5
    with pytest.raises(ValueError):
        game.credit({**valid, "accurate": False})
    m = game.payoff(
        [[1.0, 0.6, 0.4, 0.2, 0.2], [0.5, 0.5, 0.5, 0.5, 0.5]],
        [-1, 0, 0, 1, 1],
        game.read(CONFIG)["weights"],
    )
    np.testing.assert_allclose(m, [[0.5, 0.395], [0.5, 0.5]])
    with pytest.raises(ValueError, match="Unbalanced"):
        game.payoff([[1.0, 0.0, 0.0, 1.0]], [-1, 0, 1, 1], game.read(CONFIG)["weights"])
    matrix = np.array([[0.95, 0.1], [0.15, 0.85], [0.3, 0.33]])
    p, q, curve = game.equilibrium(matrix, 4096, 1.6)
    exact = game.exact(matrix)
    assert min(p) >= 0 and min(q) >= 0
    assert p.sum() == pytest.approx(1.0) and q.sum() == pytest.approx(1.0)
    assert p[2] < 0.003
    assert curve[-1]["gap"] < 0.001
    assert min(p @ matrix) <= exact <= max(matrix @ q)
    assert exact == pytest.approx(0.15 + 0.8 * (0.7 / 1.55))
    assert exact > matrix.min(axis=1).max()


def test_suites_and_axes():
    cfg = game.read(CONFIG)
    for stage, n in zip(game.STAGES, [49, 97, 49], strict=True):
        events = game.conditions(cfg, stage)
        assert events == game.conditions(cfg, stage)
        assert len(events["cases"]) == n and len(events["regimes"]) == 12
        assert events["cases"][0]["stratum"] == -1
        seen = set()
        for i, regime in enumerate(events["regimes"]):
            trials = [r["trial"] for r in events["cases"] if r["stratum"] == i]
            assert sum(t["cold"] for t in trials) * 4 == len(trials)
            assert len({t["start"] for t in trials}) == 4
            assert Counter(t["pitch_ps"] for t in trials) == Counter(
                cfg["protocol"][stage]["pitch"] * cfg["protocol"][stage]["repeats"]
            )
            for t in trials:
                assert t["start"] % 2 == (stage != "development")
                assert t["load_pn_nm"] == regime["load"]
                assert 0 < t["axial_delta"] * regime["axial_sign"] <= 0.92
                assert 0 < t["span_delta"] * regime["span_sign"] <= 0.23
                assert 0.99 <= t["scale"] <= 1.01
            seen.add((regime["load"], regime["span_sign"], regime["axial_sign"]))
        assert seen == set(itertools.product(cfg["protocol"][stage]["load"], (-1, 1), (-1, 1)))


def test_selection_excludes_unmeasured_programs_and_supports_ablations():
    cfg = game.read(CONFIG)
    suite = game.conditions(cfg, "development")
    programs = [[1, 8, 79.25 + i * 0.125, -5.25, 2] for i in range(5)]
    spec = dict(
        entrants=[dict(program=p) for p in programs],
        plan=cfg,
        development=suite,
        baselines={"initial": programs[0]},
    )
    results = []
    for value in [0.45, 0.60, 0.72, 0.3, 0.15]:
        run = dict(status="completed", admissible=True, accurate=True, delivery_fraction=value)
        results.append([run] * len(suite["cases"]))
    decision = game.select(spec, results)
    assert decision["exact_value"] == pytest.approx(0.72)
    assert decision["indices"]["modal"] == decision["indices"]["pure"] == 2
    assert decision["choices"]["pure_uncut"] == [0, 0, *programs[2][2:]]
    assert len(decision["portfolio"]["weights"]) == 4
    assert sum(decision["portfolio"]["weights"]) == pytest.approx(1.0)
    assert all(x in decision["programs"] for x in decision["choices"].values())
    with pytest.raises(ValueError, match="Mismatch"):
        game.select(spec, results[:2])
