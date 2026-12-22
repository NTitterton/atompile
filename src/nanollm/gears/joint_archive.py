"""Store and recover the direct atom-by-atom launch data for the joint design game."""

from __future__ import annotations

import numpy as np
import pyarrow as pa

from . import joint
from . import joint_game as board
from . import joint_trials as trial
from . import turn_arrays as ta

IDENTITY = dict(
    id=pa.string(),
    index=pa.int16(),
    program=pa.int8(),
    driver_cut=pa.int8(),
    follower_cut=pa.int8(),
    code=pa.string(),
    first_stage=pa.bool_(),
    case=pa.string(),
)
SETUP = dict(
    mesh=pa.string(),
    span_angstrom=pa.float64(),
    axial_angstrom=pa.float64(),
    clock=pa.int8(),
    load_pn_nm=pa.float64(),
    pitch_ps=pa.int16(),
    dt_ps=pa.float64(),
    cold_start=pa.bool_(),
    sigma_multiplier=pa.float64(),
    requested_pitches=pa.int16(),
)
OUTCOMES = dict(
    status=pa.string(),
    steps=pa.int32(),
    admissible=pa.bool_(),
    accurate=pa.bool_(),
    utility=pa.float64(),
    failed=pa.list_(pa.string()),
    credit=pa.float64(),
)
READINGS = (
    "initial_phase_teeth",
    "elapsed_ps",
    "ratio_fraction",
    "peak_phase_teeth",
    "phase_std_teeth",
    "min_r_over_sigma",
    "peak_reaction_nn",
    "peak_motor_torque_pn_nm",
    "rms_motor_torque_pn_nm",
    "positive_work_ev",
    "net_work_ev",
    "load_work_ev",
    "delta_energy_ev",
    "energy_error_ev",
    "energy_error_fraction",
    "delivery_fraction",
)
SCHEMA = pa.schema(
    {
        **IDENTITY,
        **SETUP,
        **OUTCOMES,
        "reason": pa.string(),
        **dict.fromkeys(READINGS, pa.float64()),
    },
    metadata=board.CONTEXT,
)


def identity(panel, job, name):
    i, m, code = job
    row = panel.records[i]
    a, b = trial.jm.catalog()[m]
    return dict(
        id=row["id"],
        index=i + 1,
        program=m,
        driver_cut=a,
        follower_cut=b,
        code=code,
        first_stage=panel.proposals[i]["codes"][m] == code,
        case=name,
    )


def settings(panel, job, name):
    i, m, code = job
    b = trial.brief(panel.records[i])
    case = panel.tests[i][name]
    nominal = trial.location(b, code)
    installed = nominal.shift(case["span_delta"], case["axial_delta"])
    return dict(
        mesh=trial.geometry(m).key,
        span_angstrom=installed.span,
        axial_angstrom=installed.axial,
        clock=installed.clock,
        load_pn_nm=case["load_pn_nm"],
        pitch_ps=case.get("pitch_ps", b.pitch),
        dt_ps=panel.dt,
        cold_start=case.get("cold", False),
        sigma_multiplier=case["scale"],
        requested_pitches=trial.PITCHES,
    )


def measure(row):
    """Remove the explicit installed settings only on attempts without a seated starting pose."""
    raw = {k: row[k] for k in OUTCOMES}
    if row["status"] == "unseated":
        if not row["reason"] or any(row[k] is not None for k in READINGS):
            raise ValueError("Unseated motion with readings or missing reason")
        return dict(raw, reason=row["reason"])
    if row["reason"] is not None:
        raise ValueError("Unexpected setup failure on a seated motion")
    return {**raw, **{k: row[k] for k in (*SETUP, *READINGS)}}


def flat(panel, job, name, value):
    info = identity(panel, job, name)
    config = settings(panel, job, name)
    row = {**info, **config, "reason": None, **dict.fromkeys(READINGS), **value}
    if (
        set(row) != set(SCHEMA.names)
        or measure(row) != value
        or any(row[k] != v for k, v in config.items())
    ):
        raise ValueError("Unexpected measured fields or settings")
    return row


def table(panel, records):
    rows = [
        flat(panel, job, name, records[job]["results"][name])
        for job in panel.jobs
        for name in ta.CASES
    ]
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def restore(panel, data):
    if (
        data.schema != SCHEMA
        or data.schema.metadata != board.CONTEXT
        or len(data) != 4 * len(panel.jobs)
    ):
        raise ValueError("Unexpected physical panel")
    rows = iter(data.to_pylist())
    records = {}
    for job in panel.jobs:
        i, m, c = job
        record = dict(
            id=panel.records[i]["id"],
            program=m,
            code=c,
            conditions=panel.tests[i],
            dt_ps=panel.dt,
            results={},
        )
        for name in ta.CASES:
            r = next(rows)
            if any(r[k] != v for k, v in identity(panel, job, name).items()):
                raise ValueError("Changed request, starting proposal or condition")
            z = measure(r)
            if flat(panel, job, name, z) != r:
                raise ValueError("Different installed position")
            record["results"][name] = z
        panel.check(job, record)
        records[job] = record
    return records


def game(panel, records, features):
    ids = panel.indices
    rows = tuple(panel.records[i] for i in ids)
    actions = np.array(
        [[ta.CODES.index(code) for code in panel.proposals[i]["codes"]] for i in ids], np.int16
    )
    questions = board.Requests(rows, actions, features.take(ids))

    def outcomes(key):
        return np.array(
            [
                [
                    [records[i, m, c]["results"][name][key] for name in ta.CASES]
                    for m, c in enumerate(panel.proposals[i]["codes"])
                ]
                for i in ids
            ]
        )

    return board.Game(questions, outcomes("credit"), outcomes("admissible"))


def pose(drawings, row):
    """Return the two atom groups at the actual initial state, with installation errors."""
    m = board.index(row["program"], joint.N)
    if (row["driver_cut"], row["follower_cut"]) != trial.jm.catalog()[m] or row[
        "mesh"
    ] != trial.geometry(m).key:
        raise ValueError("Unexpected drawing for this launch")
    if row["status"] == "unseated" or row["initial_phase_teeth"] is None:
        raise ValueError("No seated pose is available")
    return drawings.place(
        dict(
            program=m,
            input_teeth=0.0,
            tracking_teeth=row["initial_phase_teeth"],
            clock=row["clock"],
            span_angstrom=row["span_angstrom"],
            axial_angstrom=row["axial_angstrom"],
        )
    )
