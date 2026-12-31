"""Check the complete launch record without integrating the trajectories again."""

from copy import deepcopy

import pytest

from scripts.workshop import startup_feedback as run

a = run.api


def test_hold_out_all_of_cut_33():
    p, q = run.PHASES
    assert len(run.jobs(p)) == len(set(run.jobs(q))) == 192
    assert set(run.jobs(p)) == set(run.jobs(q))
    assert not set(run.pilots()) & set(run.jobs(p))
    assert not any(k[0] == a.TRAIN[0] for k in run.jobs(p))
    assert run.pilots()[0] == a.TRAIN


@pytest.fixture(scope="module")
def development():
    if not run.SIGNAL.is_file():
        pytest.skip("Awaiting Cut 33 calibration")
    _, earlier, expected, identity = run.prepare(False)
    doc = run.op.cycles.s.validate(run.SIGNAL, run.digest(run.SIGNAL))
    signal = run.validate_signal(doc, expected, identity)
    return earlier, expected, identity, doc, signal


def test_development(development):
    _, expected, identity, doc, signal = development
    assert len(set(signal)) > 3
    for i, g in enumerate(doc["groups"]):
        assert g["key"] == list(run.pilots()[i])
        for m, flags in {
            "step": [False, True, False],
            "live": [True] * 3,
            "frozen": [True, True, False],
        }.items():
            assert g["rows"][m]["result"]["admissible"] is flags[i]
    for change in ("speed", "tape", "sign", "charge", "drift"):
        copy = deepcopy(doc)
        trial = copy["groups"][0]["rows"]["live"]
        if change == "speed":
            trial["travel"][0][1] = 0.01
        if change == "tape":
            copy["commands"].reverse()
        if change == "sign":
            copy["training"][3] = a.COLD[0]
        if change == "charge":
            trial["result"]["positive_work_ev"] *= 0.95
        if change == "drift":
            trial["travel"][23][4] += 0.1
        with pytest.raises(ValueError):
            run.validate_signal(copy, expected, identity)


def test_both_steps_on_the_three_other_drawings(development):
    if not run.OUT.is_file():
        pytest.skip("Awaiting paired startup measurements")
    earlier, expected, identity, _, signal = development
    saved = run.store.read(run.RAW, run.store.LIMIT)
    report = run.evaluate(saved, earlier, expected, signal)
    expected_doc = dict(
        **identity,
        signal=run.digest(run.SIGNAL),
        archive=run.digest(run.RAW),
        payload=run.hash_of(saved),
        **report,
    )
    assert run.encode(expected_doc) == run.OUT.read_bytes()
    assert report["attempts"] == report["repeated"] == 960
    for group in saved:
        rows = group["rows"]
        complete = [
            rows[m]["impulse_pN_nm_ps"]
            for m in ("frozen", "reversed", "mean")
            if rows[m]["result"]["status"] == "completed"
        ]
        if complete:
            assert max(complete) - min(complete) < 1e-8
