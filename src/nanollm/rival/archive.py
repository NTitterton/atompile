"""Portable repair prompts, counterfactual edits, offered stresses and underlying launches."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pyarrow as pa

from nanollm.gears import joint_archive as trial
from nanollm.gears.tournament import fingerprint
from nanollm.workshop import examples

from . import endurance, evaluation, game, league

BUILD = pa.struct(
    dict(
        driver=pa.int8(), follower=pa.int8(), span=pa.float64(), axial=pa.float64(), clock=pa.int8()
    )
)
STRESS = pa.struct(
    dict(
        start=pa.int8(),
        **dict.fromkeys(("span", "axial", "load", "pitch", "diameter"), pa.float64()),
    )
)
ID = dict(id=pa.string(), seed=pa.int32(), arm=pa.string(), step=pa.int16(), lane=pa.int8())
DECISION = pa.schema(
    {
        **ID,
        "input": pa.string(),
        "output": pa.string(),
        "parent": BUILD,
        "installation": STRESS,
        "diagnosis": pa.int8(),
        "choice": pa.int8(),
        "selected": BUILD,
        "reward": pa.float64(),
    }
)
REPLIES = pa.schema(
    dict(
        id=pa.string(),
        candidate=pa.int8(),
        action=pa.string(),
        commanded=BUILD,
        jitter_z=pa.list_(pa.float64()),
        installed=BUILD,
        logp=pa.float64(),
        passed=pa.int8(),
        mean_credit=pa.float64(),
        score=pa.float64(),
        reward=pa.float64(),
        selected=pa.bool_(),
    )
)
OFFERS = pa.schema(
    dict(
        id=pa.string(),
        offer=pa.int8(),
        installation=STRESS,
        probability=pa.float64(),
        selected=pa.bool_(),
    )
)
LAUNCH = pa.schema(
    {
        "id": pa.string(),
        "candidate": pa.int16(),
        "case": pa.string(),
        "driver_cut": pa.int8(),
        "follower_cut": pa.int8(),
        "register": pa.int8(),
        "start": pa.int8(),
        **trial.SETUP,
        "pitch_ps": pa.float64(),
        **trial.OUTCOMES,
        "reason": pa.string(),
        **dict.fromkeys(trial.READINGS, pa.float64()),
    }
)
PANEL = pa.schema(
    dict(
        id=pa.string(),
        index=pa.int16(),
        candidate=pa.int16(),
        build=BUILD,
        installation=STRESS,
        labels=pa.list_(pa.string()),
        passed=pa.int8(),
        mean_credit=pa.float64(),
        score=pa.float64(),
    )
)
TRANSCRIPT = pa.schema(dict(id=pa.string(), sha256=pa.string(), record=pa.string()))
CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")
TABLES = {
    "decisions": DECISION,
    "replies": REPLIES,
    "offers": OFFERS,
    "launches": LAUNCH,
    "panels": PANEL,
    "measurements": LAUNCH,
    "transcripts": TRANSCRIPT,
    "evaluations": TRANSCRIPT,
}


def rows_to_table(key, rows):
    if not rows or any(x.keys() != set(TABLES[key].names) for x in rows):
        raise ValueError("Incomplete physical table")
    table = pa.Table.from_pylist(rows, schema=TABLES[key])
    if table.to_pylist() != rows:
        raise ValueError("Lossy table conversion")
    return table


def record(name, data):
    """Plain data only. Preserve floating-point measurements and full replay metadata."""
    return dict(
        id=name,
        sha256=fingerprint(data),
        record=json.dumps(data, allow_nan=False, separators=(",", ":")),
    )


def restore(row, expected):
    data = json.loads(row["record"])
    if row["id"] != expected or row["sha256"] != fingerprint(data):
        raise ValueError("Unrelated record or changed transcript")
    return data


def launches(name, index, build, stress, group, mode):
    """Use actual simulator values including the adjusted integration step whenever seated."""
    endurance.check(build, stress, mode, group)
    mesh, mount = game.placement(build, stress)
    common = dict(
        id=name,
        candidate=index,
        driver_cut=build.driver,
        follower_cut=build.follower,
        register=build.clock,
        start=stress.start,
    )
    for label, case, motion in zip(CASES, stress.trials(), group, strict=True):
        row = dict(common, case=label)
        if motion["status"] == "unseated":
            row.update(
                mesh=mesh.key,
                clock=mount.clock,
                span_angstrom=mount.span + case["span_delta"],
                axial_angstrom=mount.axial + case["axial_delta"],
                pitch_ps=case["pitch_ps"],
                load_pn_nm=case["load_pn_nm"],
                cold_start=case["cold"],
                sigma_multiplier=case["scale"],
                requested_pitches=mode["pitches"],
                dt_ps=None,
            )
        row.update(reason=None, **dict.fromkeys(trial.READINGS))
        row.update(motion)
        if trial.measure(row) != motion or set(row) != set(LAUNCH.names):
            raise ValueError("Lossy motion record")
        yield row


def decision(data, choice, offers):
    """A single parent, its challenge distribution and all five measured outcomes."""
    key = choice["id"]
    j = choice["lane"]
    width = game.settings()["training"]["children"]
    chosen = choice["choice"]
    stress = game.Installation(*choice["stress"])
    selected = data["challenge"]["sampled"][j]
    p = data["challenge"]["probabilities"][j]
    if (
        data["round"] != choice["step"]
        or len(offers) != len(p)
        or offers[selected] != stress
        or min(p) <= 0
        or not np.isclose(sum(p), 1, rtol=1e-10)
        or chosen != np.argmax(choice["rewards"])
    ):
        raise ValueError("Unrelated offers or repairs")
    decision = {k: choice[k] for k in ID}

    def build(v):
        return asdict(game.Build(*v))

    decision.update(
        input=choice["input"],
        output=choice["output"],
        parent=build(choice["parent"]),
        installation=asdict(stress),
        diagnosis=choice["diagnosis"],
        choice=chosen,
        selected=build(choice["installed"][chosen]),
        reward=choice["rewards"][chosen],
    )
    offered = [
        dict(
            id=key, offer=i, installation=asdict(s), probability=float(p[i]), selected=i == selected
        )
        for i, s in enumerate(offers)
    ]
    proposals = []
    movements = []
    for i in range(width + 1):
        b = game.Build(*choice["installed"][i])
        proposals.append(
            dict(
                id=key,
                candidate=i,
                action=choice["actions"][i],
                commanded=build(choice["commanded"][i]),
                jitter_z=choice["jitter_z"][i],
                installed=asdict(b),
                logp=data["logp"][j][i - 1] if i else None,
                passed=choice["passed"][i],
                mean_credit=choice["mean_credit"][i],
                score=choice["scores"][i],
                reward=choice["rewards"][i],
                selected=i == chosen,
            )
        )
        records = data["opening"][j] if i == 0 else data["replies"][width * j + i - 1]
        movements.extend(launches(key, i, b, stress, records, game.settings()["training"]))
    return dict(decisions=[decision], replies=proposals, offers=offered, launches=movements)


def training(root, seed, arm, *, limit=None):
    """Verify the recorded trajectory before producing any labeled example."""
    origin, proposals = examples.examples(root, seed, arm, limit=limit)
    _, folder = league.locations(root, seed, arm)
    tables = {k: [] for k in ("decisions", "replies", "offers", "launches", "transcripts")}
    lanes = len(game.openings())
    for step in range(limit or game.settings()["training"]["rounds"]):
        raw = league.restore(folder / f"round-{step:03}.json.gz")
        tables["transcripts"].append(record(f"{seed}.{arm}.{step:03}", raw))
        options = game.offered(seed, step)
        for j, offers in enumerate(options):
            item = proposals[lanes * step + j]
            output = decision(raw["round"], item, offers)
            for k, v in output.items():
                tables[k].extend(v)
    return origin, {k: rows_to_table(k, v) for k, v in tables.items()}


def deployment(root, stage, book, selections):
    spec = evaluation.admitted(stage, book, selections)
    experiment, builds, stresses = spec
    records, meta = endurance.read(root, stage, spec)
    assignments = [[] for _ in builds]
    for name, slots in experiment["groups"].items():
        options = (
            [f"lane-{j}" for j in range(len(slots))]
            if stage == "validation"
            else ["chosen", "intact"]
        )
        for slot, role in zip(slots, options, strict=True):
            assignments[slot].append(f"{name}/{role}")
    if not all(assignments):
        raise ValueError("Unassigned final build")
    duties = []
    measurements = []
    files = []
    for j, (stress, items) in enumerate(zip(stresses, records, strict=True)):
        key = f"{stage}.{j:04}"
        data = league.restore(evaluation.record_path(root / stage, j))
        files.append(record(key, data))
        for n, (b, values) in enumerate(zip(builds, items, strict=True)):
            report = game.report(values)
            duties.append(
                dict(
                    id=key,
                    index=j,
                    candidate=n,
                    build=asdict(b),
                    installation=asdict(stress),
                    labels=assignments[n],
                    passed=report["passed"],
                    mean_credit=report["mean_credit"],
                    score=report["grade"],
                )
            )
            measurements.extend(launches(key, n, b, stress, values, game.settings()[stage]))
    if fingerprint([x["sha256"] for x in files]) != meta["inputs"]:
        raise ValueError("Changed trial histories")
    return meta, dict(
        panels=rows_to_table("panels", duties),
        measurements=rows_to_table("measurements", measurements),
        evaluations=rows_to_table("evaluations", files),
    )
