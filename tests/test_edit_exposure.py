import importlib
from pathlib import Path

import numpy as np
import pytest

from nanollm import edit_exposure as bias
from nanollm.synthesis import space


def test_slot_weights_marginalize_to_sampler():
    a = list(range(44))
    b = [0, 2, 17]
    q = bias.mixture(a, b)
    assert q.shape == (44, 3)
    assert q.sum() == pytest.approx(1)
    assert q[0].sum() == pytest.approx(1 / 4 + 3 / 4 / 44)
    assert q[:, 0].sum() == pytest.approx(1 / 4 + 3 / 4 / 3)
    assert q[0, 0] == pytest.approx((4 + 4 / 3 + 4 / 44 + 20 / 132) / 32)
    assert q[1, 1] == pytest.approx(20 / 132 / 32)
    with pytest.raises(ValueError):
        bias.mixture(a, [2, 0])


def test_selection_changes_only_teeth_and_breaks_ties_by_code():
    menus = [[0, 17, 57], [0, 9, 16], [0, 4], [0, 1], [0, 2]]
    scores = [np.log([0.42, 0.29, 0.29]).tolist()] * 2 + [np.log([0.4, 0.6]).tolist()] * 3
    picks = bias.choices(menus, scores, "trial")
    assert picks["original"] == [0, 0, 4, 1, 2]
    assert picks["adjusted"] == [17, 9, 4, 1, 2]
    assert picks["uniform"][2:] == [4, 1, 2]
    assert picks == bias.choices(menus, scores, "trial")
    scores[0] = np.log([0.998, 0.001, 0.001]).tolist()
    assert bias.choices(menus, scores, "trial")["adjusted"][:2] == [0, 9]
    scores[1][1] = np.nan
    with pytest.raises(ValueError):
        bias.choices(menus, scores, "trial")


def test_target_label_cannot_change_mount():
    menus = [list(range(44))] * 2 + [[2, 5], [0, 3], [3, 7]]
    scores = [np.full(44, -np.log(44))] * 2 + [np.log([0.5, 0.5])] * 3
    result = bias.choices(menus, scores, "same")
    assert all(p[2:] == [2, 0, 3] for p in result.values())
    assert result["adjusted"][:2] == [1, 1]


def test_rechecks_reversal_and_mount_errors(monkeypatch):
    if not all(
        p.exists() for p in [Path("artifacts/atompile/reference.parquet"), space.parts.LIBRARY]
    ):
        pytest.skip("Requires the native contact kernel and source rotors")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    panel = importlib.import_module("edit_exposure")
    cfg = panel.teachers.load(Path("configs/synthesis.json"))
    req = space.Request(space.Window("S8-S8", space.lower("S8-S8") + 2, 0, 480, 30), 6, "delivery")
    domain = space.Domain()
    moves = [[0, 0, 4, 3, 0]]
    with panel.ThreadPoolExecutor(1) as pool:
        arena = panel.matches.Arena(domain, cfg, pool)
        (row,) = arena.evaluate("test", [req], [0], [moves])
        panel.check(row, [req], domain, cfg, 0, moves)
        row["conditions"][-1]["cold"] = False
        with pytest.raises(ValueError):
            panel.check(row, [req], domain, cfg, 0, moves)


def test_adjusted_assembly_distribution_and_ties_are_exact():
    from itertools import product
    from math import exp, log

    from nanollm.tooth_prior import rank

    menus = [[0, 4, 11], [0, 57], [2, 5], [1, 6], [0, 3, 4]]
    scores = [
        np.log(v).tolist()
        for v in ([0.55, 0.3, 0.15], [0.7, 0.3], [0.6, 0.4], [0.35, 0.65], [0.44, 0.33, 0.23])
    ]
    q = bias.mixture(*menus[:2])
    records = []
    for pos in product(*(range(len(v)) for v in scores)):
        raw = sum(s[i] for i, s in zip(pos, scores, strict=True))
        code = [m[i] for i, m in zip(pos, menus, strict=True)]
        records.append((code, raw, raw - log(q[pos[0], pos[1]])))
    z = log(sum(exp(r[2]) for r in records))
    expected = sorted(records, key=lambda x: (-x[2], x[0]))[:32]
    actual = rank(menus, scores, 32)
    for row, (codes, raw, adjusted) in zip(actual, expected, strict=True):
        assert row["program"] == codes
        assert row["log_probability"] == pytest.approx(raw)
        assert row["adjusted_log_probability"] == pytest.approx(adjusted - z)
    flat = [np.full(len(g), -np.log(len(g))) for g in menus]
    raw = rank(menus, flat, 2)
    assert [r["program"] for r in raw] == [[4, 57, 2, 1, 0], [4, 57, 2, 1, 3]]
    with pytest.raises(ValueError):
        rank(menus, scores, 33)


def test_adjustment_requires_a_policy_and_retains_same_recording(tmp_path):
    import json

    from nanollm.replay import Recorded
    from nanollm.synthesis import design
    from nanollm.tooth_prior import rank

    brief = json.loads(Path("examples/briefs/assembly.json").read_bytes())
    with pytest.raises(ValueError, match="prediction"):
        design.design(
            brief,
            tmp_path / "rejected",
            manual=["053", "159", "200", "306", "400"],
            adjust_edit_prior=True,
        )
    source = Path("examples/recordings/assembly.json")
    data = Recorded.open(source, "assembly", brief).data
    menus = [[int(code[1:]) for code in f["codes"]] for f in data["fields"]]
    proposed = rank(menus, [f["logp"] for f in data["fields"]], 8)
    assert proposed[0]["program"] == [53, 59, 0, 6, 0]
    assert len({tuple(p["program"]) for p in proposed}) == 8
