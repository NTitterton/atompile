"""Joint response to a torque source and a translating guide under matched loads."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import coupled_panel as study
from nanollm.transmission import radial as guide

from . import radial, torque
from .fetch import atomic_json, digest
from .torque import close

ROOT = Path("artifacts/atompile/coupled")
REPORT = Path("reports/coupled.json")
TABLE_NAME = "torque_support"
FILE = TABLE_NAME + ".parquet"
CONFIG = (
    "mass_ev_ps2_a2",
    "driver_inertia_ev_ps2",
    "follower_inertia_ev_ps2",
    "spring_ev_a2",
    "damping_ev_ps_a2",
    "stiffness_n_m",
    "damping_ratio",
    "stroke_angstrom",
    "centroid_offset_angstrom",
    "target_driver_rad_ps",
    "drag_ev_ps",
)
EXTRA = (
    "peak_driver_nn",
    "peak_follower_nn",
    "min_travel_angstrom",
    "max_travel_angstrom",
    "rms_travel_angstrom",
    "final_travel_angstrom",
    "final_velocity_angstrom_ps",
    "final_driver_rad_ps",
    "final_follower_rad_ps",
    "halfway_follower_turns",
    "delta_translation_ev",
    "delta_spring_ev",
    "mount_heat_ev",
)
SHARED = tuple(torque.TABLE.names[: torque.TABLE.names.index("steps")])
RESULTS = tuple(k for k in torque.RESULTS if "motor_torque" not in k) + EXTRA
TABLE = pa.schema(
    dict(
        **{k: torque.TABLE.field(k).type for k in SHARED},
        clamped=pa.bool_(),
        motor_block_sha256=pa.string(),
        **dict.fromkeys((*CONFIG, *RESULTS), pa.float64()),
        steps=pa.int32(),
        status=pa.string(),
        reason=pa.string(),
        admissible=pa.bool_(),
        credit=pa.float64(),
        failures=pa.list_(pa.string()),
    )
)


def verify(r, *, teeth=(8, 16)):
    """Recover kinetic, spring and dissipative work from motions and source settings."""
    if r["status"] == "unseated":
        if (
            r["steps"]
            or r["admissible"]
            or r["credit"]
            or not r["reason"]
            or r["failures"] != ["unseated"]
            or any(r[k] is not None for k in RESULTS)
        ):
            raise ValueError("Malformed unseated trial")
        return
    if any(r[k] is not None and not math.isfinite(r[k]) for k in (*CONFIG, *RESULTS)):
        raise ValueError("Nonfinite trajectory")
    t, n = r["elapsed_ps"], r["steps"]
    duration = r["pitch_ps"] * r["pitches"]
    close(t, n * r["dt_ps"])
    if r["reason"] is not None or not 0 <= t <= duration + 1e-9:
        raise ValueError("Bad simulation duration or reason")
    x0, x1, x = (r[k + "_travel_angstrom"] for k in ("min", "max", "final"))
    travel = max(-x0, x1)
    if not (x0 <= x <= x1 and x0 <= 0 <= x1 and 0 <= r["rms_travel_angstrom"] <= travel + 1e-12):
        raise ValueError("Inconsistent support displacement")
    if r["clamped"] and (travel or r["mount_heat_ev"] or r["final_velocity_angstrom_ps"]):
        raise ValueError("Unexpected motion at fixed support")
    gap, phase = r["min_r_over_sigma"], r["peak_phase_teeth"]
    status = (
        "slipped"
        if phase > 0.45
        else "collision"
        if gap < 0.62
        else "travel"
        if travel > r["stroke_angstrom"]
        else "completed"
    )
    if r["status"] != status:
        raise ValueError("Stopping criterion changed")
    complete = status == "completed"
    if complete:
        close(t, duration)
    driver, follower = teeth
    gear_ratio = driver / follower
    speed = math.copysign(math.tau / (driver * r["pitch_ps"]), r["load_pn_nm"])
    ideal = -speed * gear_ratio
    warm = r["condition"] == "warm"
    close(r["target_driver_rad_ps"], speed)
    close(r["drag_ev_ps"], abs(r["load_pn_nm"] / ideal) / EV_TO_PN_NM)
    for shaft, rate in (("driver", speed), ("follower", ideal)):
        end = r[f"final_{shaft}_rad_ps"]
        inertia = r[f"{shaft}_inertia_ev_ps2"]
        close(r[f"delta_{shaft}_ev"], inertia * (end**2 - (rate if warm else 0) ** 2) / 2)
    close(r["delta_translation_ev"], r["mass_ev_ps2_a2"] * r["final_velocity_angstrom_ps"] ** 2 / 2)
    close(r["delta_spring_ev"], r["spring_ev_a2"] * x**2 / 2)
    delta = sum(
        r[f"delta_{k}_ev"] for k in ("driver", "follower", "contact", "translation", "spring")
    )
    close(r["delta_energy_ev"], delta)
    a, b = (r[k + "_turns"] * math.tau for k in ("driver", "follower"))
    if abs(a * gear_ratio) > 1e-9:
        close(r["ratio_fraction"], -b / (a * gear_ratio))
    elif r["ratio_fraction"] is not None:
        raise ValueError("Unexpected ratio at a standstill")
    if n:
        close(r["throughput"], b / (ideal * t))
        half = (n // 2) * r["dt_ps"]
        close(
            r["late_throughput"],
            (b - math.tau * r["halfway_follower_turns"]) / (ideal * (t - half)),
        )
    elif r["throughput"] is not None or r["late_throughput"] is not None:
        raise ValueError("Throughput with zero steps")
    net = r["applied_torque_pn_nm"] * a / EV_TO_PN_NM
    close(r["net_work_ev"], net)
    positive, load, heat = r["positive_work_ev"], r["load_work_ev"], r["mount_heat_ev"]
    if min(positive, load, heat) < 0 or net > positive + 1e-9:
        raise ValueError("Negative work register or missing input")
    error = r["net_work_ev"] - load - heat - delta
    fraction = abs(error) / max(1e-8, positive, load + heat, abs(delta))
    close(r["energy_error_ev"], error)
    close(r["energy_error_fraction"], fraction)
    work = load / r["ideal_work_ev"]
    close(r["work_vs_ideal"], work)
    cost = positive + max(0.0, -delta)
    delivery = load / cost if complete and cost > 1e-10 else None
    if delivery is None:
        if r["delivery_fraction"] is not None:
            raise ValueError("Unexpected delivery fraction")
    else:
        close(r["delivery_fraction"], delivery)
    peak = max(r["peak_driver_nn"], r["peak_follower_nn"])
    close(r["peak_reaction_nn"], peak)
    ratio, overall, late = r["ratio_fraction"], r["throughput"], r["late_throughput"]
    checks = dict(
        completed=complete,
        ratio=ratio is not None and abs(ratio - 1) <= 0.05,
        throughput=overall is not None and 0.8 <= overall <= 1.2,
        settled=late is not None and 0.9 <= late <= 1.1,
        support=peak <= r["support_nn"],
        clearance=gap >= 0.68,
        phase=phase <= 0.3,
        energy=delivery is not None and fraction <= 0.005 and delivery <= 1 + 2 * fraction + 1e-8,
    )
    failures = [k for k, ok in checks.items() if not ok]
    if r["failures"] != failures or r["admissible"] != (not failures):
        raise ValueError("Different joint decision")
    close(r["credit"], min(work, 1.0) if not failures else 0.0)


def extract(label, trial, ref):
    if (
        ref["condition"] != label.removesuffix("_locked")
        or trial["cold"] != (ref["condition"] == "rest")
        or trial["version"] != "torque-and-support-v1"
        or trial["gain"] != 1
        or trial["ratio"] != 0.5
        or trial["request"]["loads"] != [ref["load_pn_nm"]]
    ):
        raise ValueError("Wrong joint trial or load")
    for name in ("clock", "span_angstrom", "axial_angstrom", "pitches", "dt_ps", "ideal_work_ev"):
        close(trial[name], ref[name])
    close(trial["torque_pn_nm"], ref["applied_torque_pn_nm"])
    row = dict(
        **{k: ref[k] for k in SHARED},
        clamped=label.endswith("_locked"),
        motor_block_sha256=ref["block_sha256"],
        **{k: trial[k] for k in (*CONFIG, "steps", "status", "admissible", "credit", "failures")},
        **{k: trial.get(k) for k in (*RESULTS, "reason")},
    )
    verify(row)
    return row


def parents(motor, support):
    prior = torque.validate(motor)["identity"]
    proof = radial.validate(support, motor)["proof"]
    fixed = {
        (*radial.slot(r), r["condition"]): r
        for r in pq.ParquetFile(motor / "motor_response.parquet").read().to_pylist()
    }
    k = str(proof["settings"]["primary_n_m"])
    moving = {
        radial.slot(r): r
        for r in pq.ParquetFile(support / "radial_support.parquet").read().to_pylist()
        if r["support"] == k
    }
    if len(fixed) != 2880 or len(moving) != 960:
        raise ValueError("Incomplete controls")
    return prior, proof, fixed, moving


def compare(rows, proof, parent):
    prior, reference, fixed, moving = parent
    cfg = proof["settings"]
    if proof["support"] != reference or cfg != study.read(study.PLAN):
        raise ValueError("Changed joint measurement plan")
    for source in (
        study.PLAN,
        Path(study.__file__),
        Path(study.coupled.__file__),
        Path(study.coupled.__file__).with_suffix(".c"),
    ):
        if digest(source) != proof["files"][source.name]:
            raise ValueError(f"Changed joint source {source}")
    target = {
        (name, c["case"], resolution, label.removesuffix("_locked"), label.endswith("_locked")): k
        for name, c, resolution, labels in study.scheduled(proof, prior)
        for label, k in labels.items()
    }
    table = {}
    errors = []
    for row in rows:
        key = radial.slot(row)
        index = (*key, row["condition"])
        obs = (*index, row["clamped"])
        if obs not in target:
            raise ValueError("Unexpected or repeated installation")
        stiffness = target.pop(obs)
        ref = fixed[index]
        guide_ref = moving[key]
        if (
            any(row[k] != ref[k] for k in SHARED)
            or row["motor_block_sha256"] != ref["block_sha256"]
            or row["stiffness_n_m"] != stiffness
            or row["damping_ratio"] != (cfg["zeta"] if stiffness else None)
            or row["reason"] != ref["reason"]
            or row["initial_phase_teeth"] != ref["initial_phase_teeth"]
            or row["stroke_angstrom"] != guide.STROKE
            or row["driver_inertia_ev_ps2"] <= 0
        ):
            raise ValueError("Changed installation or release")
        close(row["follower_inertia_ev_ps2"], guide_ref["inertia_ev_ps2"])
        close(row["mass_ev_ps2_a2"], guide_ref["mass_ev_ps2_a2"])
        spring = (stiffness or 0.0) / guide.TO_NEWTON_PER_METER
        close(row["spring_ev_a2"], spring)
        close(row["damping_ev_ps_a2"], 2 * cfg["zeta"] * math.sqrt(spring * row["mass_ev_ps2_a2"]))
        verify(row)
        if row["clamped"]:
            errors.append(study.check_limit(row, ref))
        else:
            table[index] = row
    if target:
        raise ValueError("Missing joint measurements")
    return table, dict(fixed=len(errors), max_relative_error=max(errors))


def missed(eligible, outcomes, draws, interval):
    """An entire installation, including all designs, belongs to one bootstrap draw."""
    if (
        eligible.shape != outcomes.shape
        or eligible.ndim != 2
        or eligible.dtype != bool
        or outcomes.dtype != bool
    ):
        raise ValueError("Expected matching boolean matrices")
    denom = eligible.sum(axis=1)
    lost = (eligible & ~outcomes).sum(axis=1)
    total = denom[draws].sum(axis=1)
    count = lost[draws].sum(axis=1)
    usable = total > 0
    return dict(
        eligible=int(denom.sum()),
        missed=int(lost.sum()),
        fraction=float(lost.sum() / denom.sum()) if denom.sum() else None,
        interval=np.quantile(count[usable] / total[usable], interval).tolist()
        if usable.any()
        else None,
        undefined_draws=int((~usable).sum()),
    )


def summarize(rows, proof, parent):
    table, check = compare(rows, proof, parent)
    prior, _, fixed, spring = parent
    programs = list(prior["designs"])
    cases = range(len(prior["cases"]))
    settings = proof["settings"]
    boot = settings["bootstrap"]
    idx = torque.draws(dict(plan=dict(bootstrap=boot), cases=prior["cases"]))
    starts = settings["starts"]

    def matrix(key):
        return np.array([[key(n, i) for n in programs] for i in cases], dtype=bool)

    passes = matrix(lambda n, i: table[n, i, "regular", "warm"]["admissible"])
    rigid = matrix(lambda n, i: fixed[n, i, "regular", "prescribed"]["admissible"])
    motor = matrix(lambda n, i: fixed[n, i, "regular", "warm"]["admissible"])
    support = matrix(lambda n, i: spring[n, i, "regular"]["admissible"])
    eligible = rigid & motor & support
    records = {}
    for j, n in enumerate(programs):
        summary = {}
        for mode in starts:
            panel = [table[n, i, "regular", mode] for i in cases]
            stats = torque.stats(panel)
            complete = [r for r in panel if r["status"] == "completed"]
            accepted = [r for r in panel if r["admissible"]]
            stats.update(
                completed_heat_ev=float(np.mean([r["mount_heat_ev"] for r in complete]))
                if complete
                else None,
                passed_delivery=float(np.mean([r["delivery_fraction"] for r in accepted]))
                if accepted
                else None,
                fixed_passed=sum(fixed[n, i, "regular", mode]["admissible"] for i in cases),
                fixed_only=sum(
                    fixed[n, i, "regular", mode]["admissible"] and not panel[i]["admissible"]
                    for i in cases
                ),
                moving_only=sum(
                    not fixed[n, i, "regular", mode]["admissible"] and panel[i]["admissible"]
                    for i in cases
                ),
            )
            summary[mode] = stats
        missed_at = [i for i in cases if eligible[i, j] and not passes[i, j]]
        summary.update(
            eligible=int(eligible[:, j].sum()),
            missed_cases=missed_at,
            reasons=dict(
                Counter(
                    why for i in missed_at for why in table[n, i, "regular", "warm"]["failures"]
                )
            ),
            all_four=int((eligible[:, j] & passes[:, j]).sum()),
        )
        records[n] = summary

    def field(name, key):
        return np.array(
            [[table[name, i, "regular", mode][key] for mode in starts] for i in cases], dtype=float
        )

    comparisons = {}
    for a, b in prior["plan"]["contrasts"]:

        def delta(k, left=a, right=b):
            return torque.contrast(
                field(left, k).mean(axis=1), field(right, k).mean(axis=1), idx, boot["interval"]
            )

        paired = [
            (table[a, i, "regular", mode], table[b, i, "regular", mode])
            for i in cases
            for mode in starts
        ]
        common = [
            (left["delivery_fraction"], right["delivery_fraction"])
            for left, right in paired
            if left["admissible"] and right["admissible"]
        ]
        comparisons[f"{a}-{b}"] = dict(
            passes=delta("admissible"),
            credit=delta("credit"),
            both_passed=len(common),
            common_delivery=np.mean(common, axis=0).tolist() if common else None,
        )

    repeats = [
        (table[n, i, "regular", mode], trial)
        for (n, i, res, mode), trial in table.items()
        if res == "refine"
    ]
    through = [(a, b) for a, b in repeats if a["status"] == b["status"] == "completed"]
    return dict(
        version=settings["version"],
        trials=len(rows),
        measurements=len(table),
        control_checks=check,
        primary=missed(eligible, passes, idx, boot["interval"]),
        warm_patterns=dict(
            Counter(
                "".join("1" if a[i, j] else "0" for a in (rigid, motor, support, passes))
                for i in cases
                for j in range(len(programs))
            )
        ),
        designs=records,
        comparisons=comparisons,
        repeat=dict(
            count=len(repeats),
            pass_flips=sum(a["admissible"] != b["admissible"] for a, b in repeats),
            both_completed=len(through),
            max_difference={
                k: max(
                    (abs(a[k] - b[k]) for a, b in through if a[k] is not None and b[k] is not None),
                    default=None,
                )
                for k in (
                    "late_throughput",
                    "peak_reaction_nn",
                    "load_work_ev",
                    "mount_heat_ev",
                    "delivery_fraction",
                )
            },
        ),
    )


def validate(folder, motor, support):
    info = study.read(folder / "manifest.json")
    path = folder / FILE
    if (
        info["sha256"] != digest(path)
        or info["motor"] != digest(motor / "manifest.json")
        or info["support"] != digest(support / "manifest.json")
    ):
        raise ValueError("Changed response or comparison data")
    data = pq.ParquetFile(path).read()
    if data.schema != TABLE:
        raise ValueError("Wrong joint table")
    report = summarize(data.to_pylist(), info["proof"], parents(motor, support))
    if report != info["report"] or any(
        info["blocks"][k] != v for k, v in report["control_checks"].items()
    ):
        raise ValueError("Different joint summary")
    return info


def build(folder=ROOT, motor=torque.ROOT, support=radial.ROOT):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    proof, prior, designs = study.setup()
    parent = parents(motor, support)
    if parent[0] != prior or parent[1] != proof["support"]:
        raise ValueError("Different original support or torque panel")
    records, stamp = study.measure(study.ROOT, proof, prior, designs)
    rows = [
        extract(label, trial, parent[2][*key, label.removesuffix("_locked")])
        for key, results in records.items()
        for label, trial in results.items()
    ]
    report = summarize(rows, proof, parent)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".combined-") as temp:
        data = Path(temp) / "data"
        data.mkdir()
        file = data / FILE
        pq.write_table(pa.Table.from_pylist(rows, schema=TABLE), file, compression="zstd")
        atomic_json(
            data / "manifest.json",
            dict(
                proof=proof,
                blocks=stamp,
                motor=digest(motor / "manifest.json"),
                support=digest(support / "manifest.json"),
                sha256=digest(file),
                report=report,
            ),
        )
        validate(data, motor, support)
        data.rename(folder)
    return report


def add_release(package, folder, motor, support):
    meta = validate(folder, motor, support)
    package.table(
        TABLE_NAME,
        "diagnostic",
        folder / FILE,
        rows=meta["report"]["trials"],
        sha256=meta["sha256"],
    )
    package.add(folder / "manifest.json", "provenance/coupled.json")
