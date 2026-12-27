"""A motor decision may use an earlier measurement, never the resulting turn."""

import math
from dataclasses import fields

import pytest

from atompile.pitch import Reading, decode


def example(policy):
    run = dict(
        run="demo",
        method=policy,
        intervals=72,
        stage="drive",
        step_fs=0.2,
        steps_per_block=1250,
        interval_ps=0.5,
        load_pn_nm=-810.0,
        samples=180001,
        gain=10.0,
        bias=1.25,
        limit=2.0,
    )
    rows = []
    for i in range(72):
        at_max = i == 1 and policy == "average"
        zero = i == 1 and policy == "instant"
        rows.append(
            dict(
                run="demo",
                method=policy,
                time_ps=0.5 * i,
                start_step=2500 * i,
                end_step=2500 * (i + 1),
                instant=1.5 if i == 1 else 1.0,
                average=0.5 if i == 1 else 1.0,
                command=2.0 if at_max else 0.0 if zero else 1.25,
                clipped=i == 1,
                drive=0.5 if i == 0 else 1.0,
                output=1.1,
                drive_rim=1.0,
                output_rim=1.1,
                peak_nn=2.0,
                positive_ev=3.0,
                input_ev=2.0,
                load_ev=1.0,
            )
        )
    return run, rows


@pytest.mark.parametrize("sensor", ["instant", "average"])
def test_no_output_in_the_observation(sensor):
    run, rows = example(sensor)
    trace = decode(run, rows)
    step = trace.decisions[1]
    assert {f.name for f in fields(step.reading)} == {"time_ps", "instant", "average"}
    assert step.reading.time_ps == 0.5
    assert trace.command(step.reading) == step.command
    assert trace.command(step.reading, sensor="instant") == 0.0
    assert trace.command(step.reading, sensor="average") == 2.0
    rows[1]["output"] = -2.0
    other = decode(run, rows).decisions[1]
    assert other.command == step.command and other.outcome != step.outcome


@pytest.mark.parametrize(
    "field,bad",
    [
        ("time_ps", 2.0),
        ("start_step", 0),
        ("average", 1.0),
        ("drive", 1.1),
        ("command", 0.0),
        ("clipped", False),
        ("peak_nn", math.inf),
        ("run", "other"),
        ("method", "instant"),
    ],
)
def test_shifted_feedback_and_altered_records(field, bad):
    run, rows = example("average")
    rows[1][field] = bad
    with pytest.raises(ValueError):
        decode(run, rows)


def test_unknown_or_unavailable_reading():
    reading = Reading(0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        reading.command("output", gain=10, bias=1.25, limit=2)
    run, rows = example("average")
    with pytest.raises(ValueError):
        decode(run, rows[:-1])
