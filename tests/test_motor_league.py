"""Four launches per decision, with fault codes, shape bonuses and reproducible actions."""

import math
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from nanollm.rival import game, league
from nanollm.workshop import motor_game as g
from nanollm.workshop import motor_play as play


def completed(**changes):
    base = dict(
        status="completed",
        admissible=True,
        failures=[],
        steps=600,
        ratio_fraction=1.0,
        throughput=1.0,
        late_throughput=1.0,
        peak_reaction_nn=7.9,
        min_r_over_sigma=0.68,
        peak_phase_teeth=0.29,
        credit=0.9,
        energy_error_fraction=0.0,
        work_vs_ideal=0.9,
    )
    return {**base, **changes}


def test_budget_and_control():
    spec = g.settings()
    budget = spec["search"]
    assert budget["launches"] == 5760
    assert budget["new_launches"] == 17040
    assert g.mode("search") == dict(pitches=16, dt=0.02)
    assert g.mode("validation") == dict(pitches=16, dt=0.01)
    assert g.mode("endurance") == dict(pitches=48, dt=0.005)
    with pytest.raises(ValueError):
        g.mode("train")
    assert play.recipe("known")["anchor"] is None
    assert play.recipe("frozen")["anchor"] == spec["anchor"] == play.recipe("motor")["anchor"]
    with pytest.raises(ValueError):
        play.recipe("speed")


@pytest.mark.parametrize(
    "label,field,beyond,code",
    [
        ("ratio", "ratio_fraction", 1.10, 7),
        ("throughput", "throughput", 0.6, 7),
        ("settled", "late_throughput", 1.2, 7),
        ("support", "peak_reaction_nn", 16.0, 6),
        ("clearance", "min_r_over_sigma", 0.62, 5),
        ("phase", "peak_phase_teeth", 0.60, 8),
    ],
)
def test_fault_margins(label, field, beyond, code):
    row = completed(failures=[label], credit=0.0, admissible=False, **{field: beyond})
    assert g.fault(row) == code
    assert g.vicinity(row) == pytest.approx(math.exp(-1))
    assert g.vicinity(completed()) == 1
    assert g.vicinity(dict(row, failures=[label, "energy"])) == 0
    assert g.vicinity(dict(row, throughput=None)) == 0


def test_crossed_failures_and_training_only_bonus():
    a = completed(
        failures=["settled", "phase", "support", "clearance"],
        credit=0.0,
        admissible=False,
        late_throughput=1.2,
        peak_reaction_nn=16.0,
        min_r_over_sigma=0.65,
        peak_phase_teeth=0.45,
    )
    b = completed(failures=["throughput"], throughput=0.71, credit=0.0, admissible=False)
    assert g.vicinity(a) == pytest.approx(math.exp(-3))
    assert g.diagnosis([a, b, b, a]) == 5
    assert g.diagnosis([a, b, b, completed()]) == 7
    assert g.diagnosis([completed()] * 4) == 0
    assert g.diagnosis([completed(), a, b, dict(a, status="slipped")]) == 2
    assert g.diagnosis([dict(status="unseated")] * 4) == 1
    with pytest.raises(ValueError):
        g.diagnosis([a, b])
    assert game.grade(g.project([completed()] * 4)) == pytest.approx(0.9)
    assert game.grade(g.project([completed()] * 4), training=True) == pytest.approx(0.95)
    assert game.grade(g.project([a] * 4)) == 0
    assert game.grade(g.project([a] * 4), training=True) == pytest.approx(0.05 * math.exp(-3))


def test_motor_feedback_has_steady_torque_and_no_prepared_label():
    b = game.openings()[1]
    s = game.Installation(2, 0.0, 0.0, 0.0, 0.0, 0.0)
    rows = [
        completed(
            cold=case["cold"],
            torque_pn_nm=case["load_pn_nm"] / 2,
            pitches=16,
            initial_phase_teeth=0.0,
            late_throughput=0.8999999,
        )
        for case in s.trials()
    ]
    prompt = g.describe(b, s, rows)
    assert "0.8999999" in prompt
    assert "Closest cold-start" in prompt and "failed_checks" not in prompt
    assert "Steady torque +/-462.50" in prompt and "work/ideal" in prompt
    assert all(prompt.count(label + " completed") == 1 for label in g.SLOTS)
    with pytest.raises(ValueError):
        g.describe(b, s, rows[::-1])


def aborted(b, case, mode):
    return dict(
        result=dict(
            status="unseated",
            failures=["unseated"],
            steps=0,
            credit=0.0,
            admissible=False,
            cold=case["cold"],
            torque_pn_nm=case["load_pn_nm"] / 2,
            pitches=16,
        ),
        motion=[],
        steps=[],
    )


def fake_context(codec, prompts):
    return None, torch.full((len(prompts),), 543, dtype=torch.long)


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr(g.motor, "launch", aborted)
    monkeypatch.setattr(g.motor, "check", lambda *a, **kw: None)
    monkeypatch.setattr(play.generate, "context", fake_context)


def test_resume_known_then_detect_change(tmp_path, stub):
    with ThreadPoolExecutor(2) as pool:
        for n in [1, 2, 2]:
            play.run("known", tmp_path, pool=pool, limit=n, codec=object(), reserve=1)
    events = []
    play.run("known", tmp_path, limit=2, portable=True, emit=lambda i, c: events.append(c))
    assert len(events) == 2 and events[0]["round"]["winners"] == [0] * 12
    assert events[0]["round"]["parents"] == events[1]["round"]["parents"]
    path = tmp_path / "known/round-000/answers.json.gz"
    saved = league.restore(path)
    saved["trials"][0][0]["result"]["credit"] = 1.0
    path.rename(tmp_path / "untouched")
    league.store(path, saved)
    with pytest.raises(ValueError, match="Altered"):
        play.run("known", tmp_path, limit=1, portable=True)


def test_update_requires_exact_replay(tmp_path, monkeypatch):
    def learn(*args):
        return {"loss": 1.0}, {"a": torch.tensor([0.1])}, {"b": torch.tensor([0.2])}

    monkeypatch.setattr(play.contest, "replay_policy", learn)
    args = [tmp_path, None, None, 0, None, None, None, None, None]
    values = dict(net=None, codec=None, check=None)
    assert play.update(*args, **values) == {"loss": 1.0}
    calls = iter([learn(), ({"loss": 1.0}, {"a": torch.tensor([0.1])}, {"b": torch.tensor([0.3])})])
    monkeypatch.setattr(play.contest, "replay_policy", lambda *a: next(calls))
    with pytest.raises(ValueError, match="optimizer"):
        play.update(*args, **values)


def test_cannot_train_with_public_rollouts(tmp_path):
    with pytest.raises(ValueError):
        play.run("motor", tmp_path, pool=object(), portable=True)
    with pytest.raises(ValueError):
        play.run("frozen", tmp_path, pool=object(), codec=object())


def test_frozen_replays_motor_once_even_with_no_private_files(tmp_path, stub, monkeypatch):
    anchor = tmp_path / "supervised"
    anchor.write_bytes(b"frozen")
    spec = {**g.settings(), "anchor": play.digest(anchor)}
    monkeypatch.setattr(g, "settings", lambda: spec)

    def sample(folder, chain, step, prompts, before, **kw):
        assert before == anchor and step == 0
        simple = play.control.mutation("known", step, game.openings() * 2, [1] * 12)
        key = play.fingerprint(dict(previous=chain, step=step, inputs=prompts))
        return None, dict(**simple, key=key, lengths=[543] * 48, states="0" * 64)

    monkeypatch.setattr(play.contest, "sample", sample)
    monkeypatch.setattr(
        play.contest,
        "replay_policy",
        lambda *args: ({"loss": 1.0}, {"a": torch.tensor([0.1])}, {"b": torch.tensor([0.2])}),
    )
    seen = []
    with ThreadPoolExecutor(2) as pool:
        for arm in ("motor", "frozen"):
            play.run(
                arm,
                tmp_path,
                pool=pool,
                limit=1,
                codec=object(),
                reserve=1,
                anchor=anchor,
                net=object(),
                check=object(),
                emit=lambda i, c: seen.append(c),
            )
    assert seen[0] == seen[1]
    assert not (tmp_path / "frozen/round-000").exists()
    file = tmp_path / "motor/round-000/optimizer.safetensors"
    file.rename(tmp_path / file.name)
    assert play.run("frozen", tmp_path, limit=1, portable=True) is None
    with pytest.raises(FileNotFoundError):
        play.run("frozen", tmp_path, limit=1)
