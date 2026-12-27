"""Keep the same installed build on each side of the static and moving comparison."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts/rival").resolve()))
    m = importlib.import_module("hold_and_turn")
    cfg = dict(sessions=1, players=["sft", "league"], core_a=10)
    sta, motion = [], []
    for i, sign in enumerate((1, -1)):
        mount = (0, 59, 81.125, -1.5, 3, 2, 925.5 * sign)
        sta.append(
            dict(
                zip(m.STILL, mount, strict=True),
                direction=sign,
                id=i,
                designs=["000/sft", "000/league"],
                core_a=10,
                passed=i == 0,
                failed=["free_force"] if i else [],
            )
        )
        for case, (s, cold) in m.CASES.items():
            if sign != s:
                continue
            for policy in cfg["players"]:
                motion.append(
                    dict(
                        zip(m.MOVING, mount, strict=True),
                        id="transfer.000." + policy,
                        case=case,
                        cold_start=cold,
                        pitch_ps=40.0,
                        sigma_multiplier=1.001,
                        admissible=True,
                    )
                )
    return m, sta, motion, cfg


def test_shared_installation(data):
    m, sta, turn, cfg = data
    turn.append(dict(turn[0], id="same.000.sft", admissible=False))
    rows = m.join(reversed(sta), reversed(turn), cfg)
    assert len(rows) == 1
    assert rows[0]["players"] == cfg["players"]
    assert rows[0]["static_ids"] == [0, 1]
    assert m.summarize(iter(rows)) == dict(
        total=1, both=0, hold_only=0, turn_only=1, neither=0, turn_only_force_tolerance=1
    )


def test_a_single_failed_start_counts(data):
    m, sta, turn, cfg = data
    for s in sta:
        s.update(passed=True, failed=[])
    for t in turn:
        t["admissible"] = t["case"] != "cold_reverse"
    result = m.join(sta, turn, cfg)
    assert result[0]["failed_starts"] == ["cold_reverse"]
    assert m.summarize(result)["hold_only"] == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda s, t: s.pop(),
        lambda s, t: t.pop(),
        lambda s, t: t.append(t[0]),
        lambda s, t: s.append(s[0]),
        lambda s, t: s[0]["designs"].append("000/league"),
        lambda s, t: s[0].update(core_a=15.0),
        lambda s, t: s[0].update(torque_pn_nm=-925.5),
        lambda s, t: t[0].update(load_pn_nm=925.4),
        lambda s, t: t[0].update(start=4),
        lambda s, t: t[0].update(span_angstrom=81.125001),
        lambda s, t: t[0].update(follower_cut=0),
        lambda s, t: t[0].update(register=1),
        lambda s, t: t[0].update(cold_start=True),
        lambda s, t: t[0].update(sigma_multiplier=1.0),
        lambda s, t: t[0].update(admissible=False),
    ],
)
def test_pairing_rejects_other_machine_or_incomplete_results(data, change):
    m, sta, turn, cfg = data
    change(sta, turn)
    with pytest.raises(ValueError):
        m.join(sta, turn, cfg)


def test_same_duty_across_players(data):
    m, sta, turn, cfg = data
    for row in turn:
        if row["id"].endswith("league"):
            row["pitch_ps"] += 0.3
    with pytest.raises(ValueError, match="duty"):
        m.join(sta, turn, cfg)


def test_count_modes_separately(data):
    m, *_ = data
    good = dict(failures=[], failed_starts=[])
    failed = dict(failures=[dict(direction=1, checks=["angle_stop", "torque"])])
    bad = ["warm_reverse"]
    group = [
        good,
        dict(good, **failed),
        dict(good, failed_starts=bad),
        dict(good, **failed, failed_starts=bad),
    ]
    assert m.summarize(group) == dict(
        total=4, both=1, turn_only=1, hold_only=1, neither=1, turn_only_force_tolerance=0
    )
