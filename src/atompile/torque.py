"""Validate motor work, shaft travel and signed paired comparisons for AtomPile."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import torque_panel as study

from .fetch import atomic_json, digest

ROOT = Path("artifacts/atompile/torque")
REPORT = Path("reports/torque.json")
TEXT, INT, REAL, FLAG = pa.string(), pa.int32(), pa.float64(), pa.bool_()
RESULTS = (
    "initial_phase_teeth",
    "elapsed_ps",
    "driver_turns",
    "follower_turns",
    "ratio_fraction",
    "throughput",
    "late_throughput",
    "peak_speed_ratio",
    "peak_phase_teeth",
    "min_r_over_sigma",
    "peak_reaction_nn",
    "peak_motor_torque_pn_nm",
    "rms_motor_torque_pn_nm",
    "net_work_ev",
    "positive_work_ev",
    "load_work_ev",
    "delta_driver_ev",
    "delta_follower_ev",
    "delta_contact_ev",
    "delta_energy_ev",
    "energy_error_ev",
    "energy_error_fraction",
    "delivery_fraction",
    "work_vs_ideal",
)
TABLE = pa.schema(
    dict(
        split=TEXT,
        design=TEXT,
        source=TEXT,
        driver_edit=INT,
        follower_edit=INT,
        atoms=INT,
        case=INT,
        group=INT,
        resolution=TEXT,
        condition=TEXT,
        driver_start=INT,
        pitch_ps=REAL,
        load_pn_nm=REAL,
        span_delta=REAL,
        axial_delta=REAL,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        clock=INT,
        scale=REAL,
        support_nn=REAL,
        dt_ps=REAL,
        pitches=INT,
        applied_torque_pn_nm=REAL,
        ideal_work_ev=REAL,
        steps=INT,
        status=TEXT,
        reason=TEXT,
        **dict.fromkeys(RESULTS, REAL),
        admissible=FLAG,
        failures=pa.list_(TEXT),
        credit=REAL,
        block_sha256=TEXT,
    )
)


def close(value, expected):
    if value is None or not math.isclose(value, expected, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Incorrect torque accounting {value} vs {expected}")


def verify(row):
    """Check all reported work terms using only the archived scalar results."""
    done = row["status"] == "completed"
    if row["status"] not in ("unseated", "slipped", "collision", "completed"):
        raise ValueError("Unknown motor state")
    if row["status"] == "unseated":
        if (
            row["admissible"]
            or row["credit"]
            or row["steps"]
            or not row["reason"]
            or row["failures"] != ["unseated"]
            or any(row[k] is not None for k in RESULTS)
        ):
            raise ValueError("Unexpected result for unseated trial")
        return
    t = row["elapsed_ps"]
    duration = row["pitch_ps"] * row["pitches"]
    close(t, row["steps"] * row["dt_ps"])
    if not 0 <= t <= duration + 1e-9 or row["reason"] is not None:
        raise ValueError("Bad run duration or status")
    if done:
        close(t, duration)
    x, y = row["driver_turns"], row["follower_turns"]
    if abs(x) > 1e-9:
        close(row["ratio_fraction"], -2 * y / x)
    sign = math.copysign(1.0, row["load_pn_nm"])
    speed = row["throughput"]
    if t:
        close(speed, -sign * y * 16 * row["pitch_ps"] / t)
    if row["condition"] == "prescribed":
        if row["applied_torque_pn_nm"] is not None or row["peak_motor_torque_pn_nm"] is None:
            raise ValueError("A prescribed trajectory requires measured torque")
        close(x, sign * t / (row["pitch_ps"] * 8))
    else:
        close(row["applied_torque_pn_nm"], row["load_pn_nm"] / 2)
        close(row["net_work_ev"], row["applied_torque_pn_nm"] * 2 * math.pi * x / EV_TO_PN_NM)
        close(
            row["delta_energy_ev"],
            sum(row[k] for k in ("delta_driver_ev", "delta_follower_ev", "delta_contact_ev")),
        )
    delivered, positive, net, change = (
        row[k] for k in ("load_work_ev", "positive_work_ev", "net_work_ev", "delta_energy_ev")
    )
    if min(delivered, positive) < 0 or positive + 1e-9 < net:
        raise ValueError("Impossible supplied or delivered work")
    relative = abs(net - delivered - change) / max(1.0e-8, positive, delivered, abs(change))
    close(row["energy_error_ev"], net - delivered - change)
    close(row["energy_error_fraction"], relative)
    expected = abs(row["load_pn_nm"]) * row["pitches"] * 2 * math.pi / (16 * EV_TO_PN_NM)
    close(row["ideal_work_ev"], expected)
    close(row["work_vs_ideal"], delivered / expected)
    cost = positive + max(0.0, -change)
    if done and cost > 1e-10 and (row["condition"] != "prescribed" or relative < 0.02):
        close(row["delivery_fraction"], delivered / cost)
    elif row["delivery_fraction"] is not None:
        raise ValueError("Delivery ratio recorded on a partial run")
    phase, gap = row["peak_phase_teeth"], row["min_r_over_sigma"]
    state = "slipped" if phase > 0.45 else "collision" if gap < 0.62 else "completed"
    if state != row["status"]:
        raise ValueError("Trajectory does not match stopping condition")
    frac = row["delivery_fraction"]
    checks = {
        "completed": done,
        "ratio": row["ratio_fraction"] is not None and abs(row["ratio_fraction"] - 1) <= 0.05,
        "throughput": speed is not None and 0.8 <= speed <= 1.2,
        "settled": row["late_throughput"] is not None and 0.9 <= row["late_throughput"] <= 1.1,
        "support": row["peak_reaction_nn"] <= row["support_nn"],
        "clearance": gap >= 0.68,
        "phase": phase <= 0.3,
        "energy": relative <= 0.005 and frac is not None and frac <= 1 + 2 * relative + 1.0e-8,
    }
    failures = [k for k, v in checks.items() if not v]
    if row["failures"] != failures or row["admissible"] != (not failures):
        raise ValueError("Different mechanical decision")
    close(row["credit"], min(1.0, delivered / expected) if not failures else 0.0)


def extract(plan, name, c, res, mode, data):
    cfg = plan["plan"]
    design = plan["designs"][name]
    mount = design["mount"]
    req = study.schedule(cfg, c, res)
    obs = data["trials"][mode]
    row = dict(
        split="diagnostic",
        design=name,
        source=design["table"],
        driver_edit=design["program"][0],
        follower_edit=design["program"][1],
        atoms=design["atoms"],
        case=c["case"],
        group=c["group"],
        resolution=res,
        condition=mode,
        driver_start=req.start,
        pitch_ps=float(req.pitch_ps),
        load_pn_nm=float(req.loads[0]),
        span_delta=req.span_delta,
        axial_delta=req.axial_delta,
        scale=req.scale,
        span_angstrom=mount["span"] + req.span_delta,
        axial_angstrom=mount["axial"] + req.axial_delta,
        clock=(mount["clock"] - req.start) % 16,
        support_nn=float(req.support_nn),
        dt_ps=req.dt_ps,
        pitches=cfg["pitches"],
        applied_torque_pn_nm=None if mode == "prescribed" else req.loads[0] / 2,
        ideal_work_ev=abs(req.loads[0]) * cfg["pitches"] * 2 * math.pi / (16 * EV_TO_PN_NM),
        **{k: obs.get(k) for k in RESULTS},
        reason=obs.get("reason"),
        **{k: obs[k] for k in ("steps", "status", "admissible", "failures", "credit")},
        block_sha256=data["sha256"],
    )
    if mode != "prescribed":
        spec = asdict(req)
        spec["loads"] = list(req.loads)
        if (
            obs["version"] != "constant-torque-v1"
            or obs["request"] != spec
            or obs["cold"] != (mode == "rest")
            or obs["gain"] != 1
            or obs["ratio"] != 0.5
            or obs["pitches"] != row["pitches"]
        ):
            raise ValueError("Changed shaft settings")
        close(obs["torque_pn_nm"], row["applied_torque_pn_nm"])
    elif obs["status"] != "unseated" and (
        obs["cold_start"]
        or obs["sigma_multiplier"] != req.scale
        or obs["requested_pitches"] != row["pitches"]
        or obs["load_pn_nm"] != req.loads[0]
        or obs["pitch_ps"] != req.pitch_ps
    ):
        raise ValueError("Different prescribed-speed control")
    if mode != "prescribed" or obs["status"] != "unseated":
        for k in ("clock", "span_angstrom", "axial_angstrom", "dt_ps", "ideal_work_ev"):
            close(obs[k], row[k])
    verify(row)
    return row


def stats(rows):
    complete = [r for r in rows if r["status"] == "completed"]
    passed = [r for r in rows if r["admissible"]]

    def avg(items, k):
        vals = [r[k] for r in items if r[k] is not None]
        return float(np.mean(vals)) if vals else None

    return dict(
        trials=len(rows),
        states=dict(Counter(r["status"] for r in rows)),
        passed=len(passed),
        pass_rate=len(passed) / len(rows),
        mean_credit=avg(rows, "credit"),
        completed_throughput=avg(complete, "throughput"),
        passed_throughput=avg(passed, "throughput"),
        completed_delivery=avg(complete, "delivery_fraction"),
        passed_work_ev=avg(passed, "load_work_ev"),
        mean_peak_nn=avg(complete, "peak_reaction_nn"),
        completed_failures=dict(Counter(k for r in complete for k in r["failures"])),
    )


def draws(plan):
    args = plan["plan"]["bootstrap"]
    rng = np.random.default_rng(args["seed"])
    by_group = {}
    for c in plan["cases"]:
        by_group.setdefault(c["group"], []).append(c["case"])
    return np.hstack([rng.choice(g, size=(args["draws"], len(g))) for g in by_group.values()])


def contrast(a, b, idx, interval):
    d = a - b
    samples = d[idx].mean(axis=1)
    return dict(
        left=float(a.mean()),
        right=float(b.mean()),
        difference=float(d.mean()),
        interval=np.quantile(samples, interval).tolist(),
        wins=int((d > 0).sum()),
        ties=int((d == 0).sum()),
        losses=int((d < 0).sum()),
    )


def summarize(plan, rows):
    cfg = plan["plan"]
    modes = cfg["conditions"]
    lookup = {(r["design"], r["case"], r["resolution"], r["condition"]): r for r in rows}
    names = list(cfg["programs"])
    expected = {
        (name, c["case"], res, k)
        for c in plan["cases"]
        for name in names
        for res in ("regular", "refine")
        if res == "regular" or c["refine"]
        for k in modes
    }
    if set(lookup) != expected or len(rows) != len(expected):
        raise ValueError("Missing, repeated or extra torque trial")
    ids = sorted(c["case"] for c in plan["cases"])
    idx = draws(plan)
    interval = cfg["bootstrap"]["interval"]

    def array(name, field, m):
        return np.array(
            [[lookup[name, i, "regular", k][field] for k in m] for i in ids], dtype=float
        ).mean(axis=1)

    def compare(a, b, ma, mb):
        return {
            field: contrast(array(a, field, ma), array(b, field, mb), idx, interval)
            for field in ("admissible", "credit")
        }

    free = ("warm", "rest")
    groups = {}
    for name in names:
        reg = [r for r in rows if r["design"] == name and r["resolution"] == "regular"]
        paired = [
            (lookup[name, i, "regular", k], r)
            for (a, i, res, k), r in lookup.items()
            if a == name and res == "refine"
        ]
        groups[name] = dict(
            torque=stats([r for r in reg if r["condition"] in free]),
            conditions={k: stats([r for r in reg if r["condition"] == k]) for k in modes},
            speed={
                str(p): stats([r for r in reg if r["condition"] in free and r["pitch_ps"] == p])
                for p in cfg["pitch_ps"]
            },
            sensitivity=dict(
                count=len(paired),
                pass_changes=sum(a["admissible"] != b["admissible"] for a, b in paired),
                mean_abs_credit_difference=float(
                    np.mean([abs(a["credit"] - b["credit"]) for a, b in paired])
                ),
            ),
            warm_vs_prescribed=compare(name, name, ["warm"], ["prescribed"]),
            rest_vs_warm=compare(name, name, ["rest"], ["warm"]),
        )
    contrasts = {a + "_vs_" + b: compare(a, b, free, free) for a, b in cfg["contrasts"]}
    return dict(
        version="torque-comparison-v1",
        primary=cfg["primary"],
        study=fingerprint(plan),
        bootstrap=cfg["bootstrap"],
        installations=len(ids),
        regular=sum(r["resolution"] == "regular" for r in rows),
        total=len(rows),
        steps=sum(r["steps"] for r in rows),
        contrasts=contrasts,
        designs=groups,
    )


def speed_sources(plan):
    """Disambiguate the two speed files in the frozen v1 trial receipt.

    The simulation used basenames. The last speed.json was the config. Check
    the report against the copy in the pre-run protocol commit a90bd07 and
    also rejoin its two selected programs to the physical inputs.
    """
    config = Path("configs/speed.json")
    report = study.SPEED
    expected = {
        str(config): plan["sources"][config.name],
        str(report): "c5759363291bc07c602d301de53d3bd4ae8a63f3c39863a842abeecd8b3f35cd",
    }
    if config == report or any(digest(Path(k)) != v for k, v in expected.items()):
        raise ValueError("Changed torque speed inputs")
    winners = study.read(report)["choices"]
    for name, choice in (("tip", "anchor"), ("expanded", "expanded")):
        design = plan["designs"][name]
        if design["table"] != "speed" or design["program"] != winners[choice]:
            raise ValueError("Different prior speed program")
    return expected


def validate(folder):
    file = folder / "motor_response.parquet"
    info = study.read(folder / "manifest.json")
    plan = info["identity"]
    if (
        digest(file) != info["sha256"]
        or info["speed_files"] != speed_sources(plan)
        or plan["plan"] != study.read(study.PLAN)
        or plan["cases"] != list(study.cases(plan["plan"]))
        or set(plan["designs"]) != set(plan["plan"]["programs"])
    ):
        raise ValueError("Changed torque schedule, parts or measurements")
    for src in (
        study.EXAMPLE,
        study.PLAN,
        Path(study.__file__),
        Path(study.torque.__file__),
    ):
        if plan["sources"][src.name] != digest(src):
            raise ValueError(f"Changed torque source {src}")
    table = pq.read_table(file)
    rows = table.to_pylist()
    if (
        table.schema != TABLE
        or len(rows) != info["rows"]
        or info["report"] != summarize(plan, rows)
    ):
        raise ValueError("Changed torque panel summary")
    groups = {}
    by_id = {c["case"]: c for c in plan["cases"]}
    for r in rows:
        k = r["design"], r["case"], r["resolution"]
        groups.setdefault(k, set()).add(r["block_sha256"])
        design = plan["designs"][r["design"]]
        mount = design["mount"]
        c = by_id[r["case"]]
        schedule = study.schedule(plan["plan"], c, r["resolution"])
        if (
            r["split"] != "diagnostic"
            or r["source"] != design["table"]
            or [r["driver_edit"], r["follower_edit"]] != design["program"][:2]
            or r["atoms"] != design["atoms"]
            or r["group"] != c["group"]
            or r["driver_start"] != c["start"]
            or r["clock"] != (mount["clock"] - c["start"]) % 16
            or r["dt_ps"] != schedule.dt_ps
            or r["support_nn"] != schedule.support_nn
            or r["pitches"] != plan["plan"]["pitches"]
            or any(
                r[field] != c[field]
                for field in ("load_pn_nm", "pitch_ps", "span_delta", "axial_delta", "scale")
            )
        ):
            raise ValueError("Different installation")
        close(r["span_angstrom"], mount["span"] + c["span_delta"])
        close(r["axial_angstrom"], mount["axial"] + c["axial_delta"])
        verify(r)
    if any(len(x) != 1 for x in groups.values()):
        raise ValueError("Inconsistent block hashes")
    return info


def collect(root, *, partial=False):
    cfg = study.read(study.PLAN)
    plan = study.read(root / "study.json")
    if plan["plan"] != cfg or plan["cases"] != list(study.cases(cfg)):
        raise ValueError("Wrong study")
    key = fingerprint(plan)
    rows = []
    for c in plan["cases"]:
        for res in ("regular", "refine") if c["refine"] else ("regular",):
            for label in cfg["programs"]:
                file = study.path(root, label, c["case"], res)
                if partial and not file.is_file():
                    continue
                data = study.read(file)
                inputs = dict(study=key, label=label, case=c["case"], resolution=res)
                study.check_block(data, inputs, cfg)
                rows.extend(extract(plan, label, c, res, mode, data) for mode in cfg["conditions"])
    return plan, rows


def build(root=study.ROOT, dest=ROOT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    plan, rows = collect(root)
    cfg = plan["plan"]
    if plan != study.study(cfg, study.systems(cfg)):
        raise ValueError("Use the same build as the torque simulations")
    report = summarize(plan, rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".motor-") as raw:
        folder = Path(raw) / "data"
        folder.mkdir()
        file = folder / "motor_response.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=TABLE), file, compression="zstd")
        info = dict(
            identity=plan,
            speed_files=speed_sources(plan),
            rows=len(rows),
            sha256=digest(file),
            report=report,
        )
        atomic_json(folder / "manifest.json", info)
        validate(folder)
        folder.rename(dest)
    return report


def add_release(package, folder):
    info = validate(folder)
    package.table(
        "motor_response",
        "diagnostic",
        folder / "motor_response.parquet",
        rows=info["rows"],
        sha256=info["sha256"],
    )
    package.add(folder / "manifest.json", "provenance/torque.json")
