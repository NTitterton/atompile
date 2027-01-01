"""Prevent a changed group, digit, rounding convention or tie break from changing an entry."""

import base64
from decimal import Decimal

import numpy as np
import pytest

from atompile import brake_choices as c

p, d = c.p, c.d


def rows(n):
    return {k: np.zeros((n, 32), np.float32) for k in p.names()}


def test_centering_both_roles_and_raw_base():
    vals = rows(2)
    for a in vals.values():
        a[:, 31] = 4
    for i, seed in enumerate(p.SEEDS):
        vals[f"designer-league-{seed}"][0, 3] += 2.0 + i
        vals[f"inspector-league-{seed}"][1, 4] -= 2.0 + i
    report = c.forecasts(vals)
    out = report["designer"]
    assert c.winner(out["base"][0]) == 15
    assert c.winner(out["league"][0]) == 1
    assert c.winner(out["league"][1]) == 0
    assert c.winner(report["inspector"]["league"][1]) == 2
    assert out["fixed"][0] == [p.SCALE // 16] * 16
    expected = sum(np.exp(i) / (np.exp(i) + 15) for i in (2, 3, 4)) / 3
    assert out["league"][0][1] == round(p.SCALE * expected)
    assert c.rounded([Decimal("0.0000000000005"), Decimal("0.0000000000015")]) == [0, 2]
    for wrong in ([], [p.SCALE] * 16, [0.0] * 16, [1] * 16):
        with pytest.raises(ValueError):
            c.winner(wrong)


def test_candidate_probability_tie_and_abstention():
    uniform = [p.SCALE // 16] * 16
    drafts = [d.pattern(d.REFERENCE, k) for k in d.PAIRS]
    policy = [uniform[:] for _ in drafts]
    decision = c.nominate(drafts, policy)
    assert decision["word"] == d.REFERENCE and decision["question"] is None

    def choose(i, code, amount):
        row = policy[i]
        row[0] -= amount
        row[d.ACTIONS.index(code)] += amount

    choose(0, "10", 300)
    choose(1, "10", 300)
    assert c.nominate(drafts, policy)["question"] == 0
    choose(119, "01", 300)
    best = c.nominate(drafts, policy)
    assert best["word"] == "0" * 15 + "1" and best["opportunities"] == 3
    choose(0, "10", 1)
    assert c.nominate(drafts, policy)["word"] == "1" + "0" * 15
    with pytest.raises(ValueError):
        c.nominate(drafts, policy[:-1])


def test_archive_rows():
    data = rows(120)
    data["base"][119, 23] = 2.5
    values = c.pack(data, "repeat", 0)
    archive = {c.key(*k): {} for k in c.ALL}
    archive["repeat-0"] = values
    assert np.array_equal(c.unpack(archive, "repeat")["base"], data["base"])
    values["base"] = values["base"][:-4]
    with pytest.raises(ValueError):
        c.unpack(archive, "repeat")
    data["base"][0, 0] = np.nan
    with pytest.raises(ValueError):
        c.pack(data, "repeat", 0)
    del data["base"]
    with pytest.raises(ValueError):
        c.pack(data, "repeat", 0)
    with pytest.raises(ValueError):
        c.key("test", True)


def test_raw_duplicate_check():
    buf = base64.b64encode(np.zeros(32 * 120, dtype="<f4").tobytes()).decode()
    data = {c.key(*v): {} for v in c.ALL}
    data["repeat-0"] = dict.fromkeys(p.names(), buf)
    data["repeat-0"]["base"] = buf[:-1] + "!"
    with pytest.raises(ValueError):
        c.unpack(data, "repeat")


def test_if_public():
    if not p.PRED.exists():
        pytest.skip("Awaiting five-brake choices")
    record = d.read(p.PRED, c.digest(p.PRED), p.LIMIT)
    assert record["checked"] == 1_167_360 and record["scores"] == 364_800
    assert record["version"] == p.VERSION
    panel = p.design(record["design"])
    for split in ("test", "repeat"):
        assert set(record["votes"][split]) == set(record["probabilities"][split]["designer"]) | {
            "constant",
            "position",
            "zero",
            "local",
        }
        for name, rows in record["probabilities"][split]["designer"].items():
            assert [d.ACTIONS[c.winner(row)] for row in rows] == record["votes"][split][name]
        for name, rows in record["probabilities"][split]["inspector"].items():
            assert [c.winner(row) for row in rows] == record["challenges"][split][name]
    selected = c.nominate(panel["repeat"], record["probabilities"]["repeat"]["designer"]["league"])
    assert selected == record["selected"]
