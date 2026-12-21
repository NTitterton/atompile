"""Archive the matched load-step results and repeat the accounting from turn boundaries."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import duty, kinetic
from nanollm.gears import duty_trials as study
from nanollm.mechanics import EV_TO_PN_NM

from .fetch import atomic_json, digest

ROOT = Path("artifacts/atompile/duty")
TEXT, COUNT, REAL, FLAG = pa.string(), pa.int32(), pa.float64(), pa.bool_()
POINT = pa.struct({k: REAL for k in duty.COLUMNS})
WORK = ("positive_work_ev", "net_work_ev", "load_work_ev", "delta_energy_ev")
METRICS = dict(
    status=TEXT,
    steps=COUNT,
    elapsed_ps=REAL,
    ratio_fraction=REAL,
    peak_phase_teeth=REAL,
    phase_std_teeth=REAL,
    peak_reaction_nn=REAL,
    peak_motor_torque_pn_nm=REAL,
    min_r_over_sigma=REAL,
    **dict.fromkeys(WORK, REAL),
    energy_error_ev=REAL,
    energy_error_fraction=REAL,
    delivery_fraction=REAL,
    accurate=FLAG,
    admissible=FLAG,
    utility=REAL,
)
BLOCK = pa.struct(
    dict(
        **METRICS,
        load_pn_nm=REAL,
        drag_ev_ps=REAL,
        first_step=COUNT,
        last_step=COUNT,
        peak_step=COUNT,
        start=POINT,
        end=POINT,
    )
)
SCHEDULE = pa.struct(
    dict(
        loads=pa.list_(REAL),
        pitch_ps=REAL,
        dt_ps=REAL,
        support_nn=REAL,
        start=COUNT,
        span_delta=REAL,
        axial_delta=REAL,
        scale=REAL,
    )
)
SCHEMA = pa.schema(
    dict(
        design=TEXT,
        source=TEXT,
        program=pa.list_(REAL),
        atoms=COUNT,
        case=COUNT,
        group=COUNT,
        resolution=TEXT,
        profile=TEXT,
        version=TEXT,
        schedule=SCHEDULE,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        clock=COUNT,
        driver_teeth=COUNT,
        follower_teeth=COUNT,
        dt_ps=REAL,
        steps_per_turn=COUNT,
        maximum_restart_tolerance_fraction=REAL,
        follower_inertia_ev_ps2=REAL,
        status=TEXT,
        reason=TEXT,
        steps=COUNT,
        admissible=FLAG,
        credit=REAL,
        overall=pa.struct(METRICS),
        blocks=pa.list_(BLOCK),
    )
)
PULSES = study.PROFILES[1:]


def _identity(obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return hashlib.sha256(data.encode()).hexdigest()


def close(actual, expected, name):
    if actual is None or expected is None:
        if actual is expected:
            return
    elif math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
        return
    raise ValueError(f"Inconsistent {name}")


def check_work(row, start, end, inertia, target, support):
    """Verify boundary work, conservation, accuracy and admissibility without the C kernel."""
    n, state = row["steps"], row["status"]
    if not 0 <= n <= target or state not in ("completed", "slipped", "collision"):
        raise ValueError("Impossible duration or outcome")
    if state == "completed" and n != target:
        raise ValueError("Incomplete success")
    if row["positive_work_ev"] < 0 or row["load_work_ev"] < 0:
        raise ValueError("Negative positive motor work or dissipation")
    close(row["elapsed_ps"], end["time_ps"] - start["time_ps"], "duration")
    close(row["load_work_ev"], end["load_work_ev"] - start["load_work_ev"], "dissipation")
    delta = (
        end["energy_ev"]
        - start["energy_ev"]
        + 0.5 * inertia * (end["omega_rad_ps"] ** 2 - start["omega_rad_ps"] ** 2)
    )
    close(row["delta_energy_ev"], delta, "endpoint energy")
    travel = (end["drive_rad"] - start["drive_rad"]) * 0.5
    ratio = (start["output_rad"] - end["output_rad"]) / travel if travel else None
    close(row["ratio_fraction"], ratio, "gear ratio")
    status = (
        "slipped"
        if abs(end["phase_teeth"]) > 0.45
        else "collision"
        if end["min_r_over_sigma"] < 0.62
        else "completed"
    )
    if status != state:
        raise ValueError("Inconsistent termination")
    positive, net, load, delta = (row[k] for k in WORK)
    error = net - load - delta
    fraction = abs(error) / max(1e-8, positive, load, abs(delta))
    supply = positive + max(0.0, -delta)
    delivery = (
        load / supply if state == "completed" and fraction < 0.02 and supply > 1e-10 else None
    )
    close(row["energy_error_ev"], error, "energy residual")
    close(row["energy_error_fraction"], fraction, "relative energy residual")
    close(row["delivery_fraction"], delivery, "delivery")
    measures = {
        k: np.asarray(np.nan if row[k] is None else row[k]) for k in METRICS if k != "status"
    }
    measures.update(
        state=np.asarray(kinetic.STATES.index(state)), completion=np.asarray(n / target)
    )
    score, passed, accurate = kinetic.assess(measures, support, "delivery")
    close(row["utility"], float(score), "utility")
    if bool(passed) != row["admissible"] or bool(accurate) != row["accurate"]:
        raise ValueError("Inconsistent mechanical feasibility")


def check_trial(row, mount):
    plan = row["schedule"]
    blocks, loads = row["blocks"], plan["loads"]
    elapsed = plan["pitch_ps"] * 8
    n = math.ceil(elapsed / plan["dt_ps"])
    dt = elapsed / n
    if (
        row["version"] != "load-steps-v1"
        or (row["driver_teeth"], row["follower_teeth"]) != (8, 16)
        or row["steps_per_turn"] != n
        or row["dt_ps"] != dt
        or row["follower_inertia_ev_ps2"] <= 0
        or not 0 <= row["maximum_restart_tolerance_fraction"] <= 1
        or row["clock"] != (mount["clock"] - plan["start"]) % 16
        or row["span_angstrom"] != mount["span"] + plan["span_delta"]
        or row["axial_angstrom"] != mount["axial"] + plan["axial_delta"]
    ):
        raise ValueError("Other mount or time integration")
    if row["status"] == "unseated":
        if (
            row.get("reason") not in duty.UNSEATED
            or row.get("overall") is not None
            or blocks
            or row["steps"] != 0
            or row["admissible"]
            or row["credit"] != 0
        ):
            raise ValueError("Invalid failed start")
        return
    if row.get("reason") or not 1 <= len(blocks) <= len(loads):
        raise ValueError("Wrong turn count")
    total = row["overall"]
    support = plan["support_nn"]
    inertia = row["follower_inertia_ev_ps2"]
    rate = math.copysign(math.tau / elapsed, loads[0])
    for j, b in enumerate(blocks):
        lo, hi, begin, end = b["first_step"], b["last_step"], b["start"], b["end"]
        if (
            b["load_pn_nm"] != loads[j]
            or lo != n * j
            or hi != lo + b["steps"]
            or not lo <= b["peak_step"] <= hi
            or (j and begin != blocks[j - 1]["end"])
            or (b["status"] != "completed" and j != len(blocks) - 1)
        ):
            raise ValueError("Altered load schedule or discontinuous motion")
        for p, x in [(lo, begin), (hi, end)]:
            close(x["time_ps"], p * dt, "time")
            close(x["drive_rad"], p * dt * rate, "driver angle")
            if b["peak_reaction_nn"] + 1e-8 < x["reaction_nn"]:
                raise ValueError("Reaction exceeds peak")
        close(b["drag_ev_ps"], abs(2 * loads[j] / EV_TO_PN_NM / rate), "drag")
        check_work(b, begin, end, inertia, n, support)
    if (
        blocks[0]["start"]["load_work_ev"] != 0
        or total["steps"] != blocks[-1]["last_step"]
        or total["steps"] != row["steps"]
        or row["status"] != total["status"]
        or total["status"] != blocks[-1]["status"]
    ):
        raise ValueError("Wrong total length or termination")
    for k in WORK:
        close(total[k], sum(b[k] for b in blocks), k)
    for k, f in [
        ("peak_reaction_nn", max),
        ("peak_phase_teeth", max),
        ("peak_motor_torque_pn_nm", max),
        ("min_r_over_sigma", min),
    ]:
        close(total[k], f(b[k] for b in blocks), k)
    check_work(total, blocks[0]["start"], blocks[-1]["end"], inertia, n * len(loads), support)
    passed = total["admissible"] and all(b["admissible"] for b in blocks)
    if passed != row["admissible"] or row["credit"] != (
        min(1.0, total["delivery_fraction"]) if passed else 0.0
    ):
        raise ValueError("Invalid delivery credit")


def collect(identity, choices, records):
    """Keep trajectories paired and include every failure, including failures at time zero."""
    cfg = identity["plan"]
    designs = [*cfg["beam"], *cfg["programs"]]
    if set(choices) != set(designs) or identity["cases"] != list(study.cases(cfg)):
        raise ValueError("Different arms or variation")
    rows = []
    expected = set()
    key = _identity(identity)
    adapters = set()
    for name in designs:
        spec = choices[name]
        meta = spec["choice"]
        if spec["study"] != key or spec["design"] != name or len(meta["program"]) != 5:
            raise ValueError("Foreign selection")
        if name in cfg["beam"]:
            if meta["source"] != "beam" or meta["report"] != cfg["reference_sha256"]:
                raise ValueError("Wrong beam reference")
        else:
            if meta["source"] != "standalone" or (name == "uniform_search") != (
                meta["adapter"] is None
            ):
                raise ValueError("Wrong optimizer")
            if name != "uniform_search":
                adapters.add(meta["adapter"])
        for case in identity["cases"]:
            i = case["case"]
            for resolution in ("regular", "refine") if case["refine"] else ("regular",):
                k = (name, i, resolution)
                expected.add(k)
                trials = records[k]
                study.check_group(cfg, case, resolution, trials)
                for profile in study.PROFILES:
                    row = trials[profile]
                    check_trial(row, meta["mount"])
                    rows.append(
                        dict(
                            design=name,
                            source=meta["source"],
                            program=meta["program"],
                            atoms=meta["atoms"],
                            case=i,
                            group=case["group"],
                            resolution=resolution,
                            profile=profile,
                            **row,
                        )
                    )
    if set(records) != expected or len(adapters) != 1:
        raise ValueError("Different candidate checkpoint or group count")
    return rows


def mean(values):
    return float(np.mean(values)) if values else None


def tally(rows):
    passed = [r for r in rows if r["admissible"]]
    return dict(
        trials=len(rows),
        passed=len(passed),
        status=dict(Counter(r["status"] for r in rows)),
        mean_credit=mean([r["credit"] for r in rows]),
        delivery_on_pass=mean([r["credit"] for r in passed]),
        first_failed_turn=dict(
            Counter(
                next(
                    (str(j + 1) for j, b in enumerate(r["blocks"]) if not b["admissible"]),
                    "unseated" if not r["blocks"] else "total",
                )
                for r in rows
                if not r["admissible"]
            )
        ),
    )


def paired(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Unmatched comparison")
    matched = [
        (x["credit"], y["credit"])
        for x, y in zip(left, right, strict=True)
        if x["admissible"] and y["admissible"]
    ]
    return dict(
        trials=len(left),
        both=len(matched),
        left_only=sum(
            x["admissible"] and not y["admissible"] for x, y in zip(left, right, strict=True)
        ),
        right_only=sum(
            y["admissible"] and not x["admissible"] for x, y in zip(left, right, strict=True)
        ),
        mean_credit_difference=mean(
            [x["credit"] - y["credit"] for x, y in zip(left, right, strict=True)]
        ),
        delivery_on_common_pass=[mean([a for a, _ in matched]), mean([b for _, b in matched])],
    )


def sensitivity(identity, differences):
    """One credit difference per installation. Keep both schedules together in every draw."""
    cases = identity["cases"]
    cfg = identity["plan"]["bootstrap"]
    if set(differences) != {c["case"] for c in cases}:
        raise ValueError("Missing installations")
    rng = np.random.default_rng(cfg["seed"])
    draws = np.zeros(cfg["draws"])
    for group in sorted({c["group"] for c in cases}):
        v = np.array([differences[c["case"]] for c in cases if c["group"] == group])
        draws += rng.choice(v, (len(draws), len(v))).sum(axis=1)
    return np.quantile(draws / len(cases), cfg["interval"]).tolist()


def summarize(identity, choices, records):
    cfg = identity["plan"]
    cases = [c["case"] for c in identity["cases"]]
    repeat = [c["case"] for c in identity["cases"] if c["refine"]]
    left, right = cfg["primary"]

    def get(name, profiles=PULSES, ids=cases, res="regular"):
        return [records[name, i, res][p] for i in ids for p in profiles]

    comparison = paired(get(left), get(right))
    diff = {
        i: paired(get(left, ids=[i]), get(right, ids=[i]))["mean_credit_difference"] for i in cases
    }
    comparison.update(
        left=left,
        right=right,
        installations=len(diff),
        paired_interval=sensitivity(identity, diff),
        by_pitch_sign=[
            dict(pitch_ps=pitch, sign=sign, **paired(get(left, ids=ids), get(right, ids=ids)))
            for pitch in cfg["pitch_ps"]
            for sign in cfg["signs"]
            if (
                ids := [
                    c["case"]
                    for c in identity["cases"]
                    if (c["pitch_ps"], c["sign"]) == (pitch, sign)
                ]
            )
        ],
        half_step=paired(get(left, PULSES, repeat, "refine"), get(right, PULSES, repeat, "refine")),
        matched_regular=paired(get(left, PULSES, repeat), get(right, PULSES, repeat)),
    )
    results = {}
    for name in choices:
        regular = get(name, study.PROFILES, repeat)
        refined = get(name, study.PROFILES, repeat, "refine")
        steady = get(name, ("steady",))
        results[name] = dict(
            choice=choices[name]["choice"],
            stepped=tally(get(name)),
            profiles={p: tally(get(name, (p,))) for p in study.PROFILES},
            compared_to_steady={p: paired(get(name, (p,)), steady) for p in PULSES},
            light_minus_heavy=paired(get(name, (PULSES[0],)), get(name, (PULSES[1],))),
            refined_minus_regular=paired(refined, regular),
            maximum_credit_change=max(
                abs(x["credit"] - y["credit"]) for x, y in zip(refined, regular, strict=True)
            ),
        )
    rows = [r for v in records.values() for r in v.values()]
    return dict(
        study=_identity(identity),
        plan=cfg,
        trajectories=len(rows),
        steps=sum(r["steps"] for r in rows),
        turns_started=sum(len(r["blocks"]) for r in rows),
        maximum_restart_fraction=max(r["maximum_restart_tolerance_fraction"] for r in rows),
        primary=comparison,
        results=results,
    )


def validate(path):
    """Check the stored trajectories using only public reference metadata and the table."""
    info = study.read(path / "manifest.json")
    table = path / "load_steps.parquet"
    if digest(table) != info["sha256"] or not pq.read_schema(table).equals(SCHEMA):
        raise ValueError("Modified schedule table")
    data = pq.ParquetFile(table).read().to_pylist()
    records = {}
    for row in data:
        group = records.setdefault((row["design"], row["case"], row["resolution"]), {})
        if row["profile"] in group:
            raise ValueError("Duplicate profile")
        trial = {
            k: v
            for k, v in row.items()
            if k
            not in (
                "design",
                "case",
                "resolution",
                "profile",
                "source",
                "program",
                "atoms",
                "group",
            )
            and v is not None
        }
        group[row["profile"]] = trial
    identity, choices = info["identity"], info["choices"]
    rows = collect(identity, choices, records)
    if pa.Table.from_pylist(rows, schema=SCHEMA).to_pylist() != data:
        raise ValueError("Unexpected trajectory labels")
    if info["rows"] != len(data) or summarize(identity, choices, records) != info["report"]:
        raise ValueError("Inconsistent load study summary")
    return info


def build(root=study.ROOT, examples=study.PORTABLE, dest=ROOT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    identity, records = study.run(root, examples, None, 2, True)
    names = [*identity["plan"]["beam"], *identity["plan"]["programs"]]
    choices = {name: study.read(root / name / "design.json") for name in names}
    rows = collect(identity, choices, records)
    report = summarize(identity, choices, records)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".load-") as temp:
        stage = Path(temp) / "duty"
        stage.mkdir()
        path = stage / "load_steps.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, compression="zstd")
        atomic_json(
            stage / "manifest.json",
            dict(
                identity=identity,
                choices=choices,
                rows=len(rows),
                sha256=digest(path),
                report=report,
            ),
        )
        validate(stage)
        stage.rename(dest)
    return report


def add_release(package, folder):
    info = validate(folder)
    if info["identity"]["plan"] != study.settings():
        raise ValueError("Changed study plan")
    package.table(
        "load_steps",
        "diagnostic",
        folder / "load_steps.parquet",
        rows=info["rows"],
        sha256=info["sha256"],
    )
    package.add(folder / "manifest.json", "provenance/load-steps.json")
