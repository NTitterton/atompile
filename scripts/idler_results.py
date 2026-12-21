"""Reconstruct gear travel, energy accounts and independent paired tests of the free idler."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import idler_turns as jobs
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission import free_idler as fi

NAME = "free-idler"
ARCHIVE = NAME + "-runs.json.gz"
RECEIPT = NAME + ".json"
TABLE = NAME + ".csv"
PERIODS = np.array([math.tau / i for i in (8, 16, 32)])


def same(x, y):
    if not np.isfinite(x).all() or not np.allclose(x, y, atol=1e-9, rtol=1e-10):
        raise ValueError(f"Inconsistent measurement: {x} vs {y}")


def phases(q):
    i = q.request.start
    j, k = q.layout.clocks
    a, b, c = PERIODS
    y = math.pi + b * (0.5 + j - i)
    return np.array([a * i, y, math.pi + c * (0.5 + k - y / b)])


def peaks(t, r, contact, gear):
    poses = contact["poses"]
    n = r["steps"]
    if (
        [p["step"] for p in poses] != sorted({0, n, *r["peak_steps"]})
        or poses[0]["state"] != r["initial"]
        or poses[-1]["state"] != r["final"]
        or not 0 <= contact["max_difference"] < 1e-8
        or not (len(r["peak_steps"]) == len(r["peaks_nn"]) == len(r["tracking"]) == 3)
        or not (len(r["range_angstrom"]) == len(r["clearances"]) == 2)
    ):
        raise ValueError("Missing support peaks")
    for p in poses:
        i = p["step"]
        x = np.asarray(p["state"])
        if x.shape != (25,) or not np.isfinite(x).all() or not 0 <= i <= n:
            raise ValueError("Bad recorded pose")
        same(x[0], i * t.dt)
        # Forces in the exported records are the forces on the right member at each link.
        slide = r["spring_ev_a2"] * x[7] + r["damping_ev_ps_a2"] * x[8]
        norm = EV_PER_ANGSTROM_TO_NN * np.array(
            [
                math.hypot(*x[12:15]),
                math.hypot(*(x[12:15] - x[19:22])),
                math.hypot(slide, x[20], x[21]),
            ]
        )
        for k, j in enumerate(r["peak_steps"]):
            if i == j:
                same(norm[k], r["peaks_nn"][k])
        a, b, c = (x[1:4] - phases(t)) / PERIODS
        if (
            np.any(norm > np.array(r["peaks_nn"]) + 1e-8)
            or np.any(np.abs([a + b, b + c, c - a]) > np.array(r["tracking"]) + 1e-8)
            or np.any(x[[17, 24]] < np.array(r["clearances"]) - 1e-8)
            or not r["range_angstrom"][0] <= x[7] <= r["range_angstrom"][1]
            or not 0 <= x[9] <= r["load_work_ev"]
            or not 0 <= x[10] <= r["mount_heat_ev"]
        ):
            raise ValueError("Pose outside extrema")
        if gear is not None:
            d, h, e, z = gear.train.mounts
            active = jobs.replace(gear.train, mounts=(d, h, e + x[7], z))
            ab, bc = active.contact(x[1:4])
            np.testing.assert_allclose(np.r_[ab, bc], x[11:25], atol=1e-8, rtol=1e-9)
    same(r["peak_reaction_nn"], max(r["peaks_nn"]))
    same(r["min_r_over_sigma"], min(r["clearances"]))
    same(r["peak_phase_teeth"], max(r["tracking"]))


def check(t, item, stock=None):
    jobs.matches(item, t)
    r = item["result"]
    q = t.request
    units = q.load / EV_TO_PN_NM
    rate = math.copysign(1 / q.pitch, q.load)
    ideal = PERIODS * rate * np.array([1.0, -1.0, 1.0])
    same(r["target_rates_rad_ps"], ideal)
    same(r["torque_pn_nm"], t.gain * q.load / 4)
    same(r["drag_ev_ps"], units / ideal[2])
    same(r["ideal_work_ev"], abs(units) * PERIODS[2] * t.pitches)
    same(r["requested_steps"] * t.dt, t.pitches * q.pitch)
    d, e = t.layout.spans
    h, z = t.layout.shifts
    same(r["mounts"], [d + q.dx1, h + q.dz1, e + q.dx2, z + q.dz2])
    mass = r["mass_ev_ps2_a2"]
    spring = r["spring_ev_a2"]
    same(spring, t.stiffness / fi.radial.TO_NEWTON_PER_METER)
    same(r["damping_ev_ps_a2"], 2 * t.zeta * math.sqrt(mass * spring))
    if r["atoms"] <= 63886 or r["flywheel_gap_angstrom"] <= 3 * 3.4 * 1.05:
        raise ValueError("Missing flywheel or invalid separation")
    gear = None
    if stock is not None:
        gear = stock.machine(t.layout, q)
        config = fi.setup(gear, t.pitches, t.dt, t.gain, t.stiffness, t.zeta)
        for k in ("inertias_ev_ps2", "mass_ev_ps2_a2", "atoms", "flywheel_gap_angstrom"):
            same(r[k], config[k])
    n = r["steps"]
    if r["status"] == "unseated":
        if n or not r["reason"]:
            raise ValueError("Invalid seating failure")
        return
    if not 0 < n <= r["requested_steps"]:
        raise ValueError("Invalid integration count")
    peaks(t, r, item["contact"], gear)
    first, last = map(np.asarray, (r["initial"], r["final"]))
    a, b, c = (last[1:4] - phases(t)) / PERIODS
    status = (
        "slipped"
        if max(abs(a + b), abs(b + c)) > 0.45
        else "collision"
        if min(last[17], last[24]) < 0.62
        else "travel"
        if abs(last[7]) > fi.radial.STROKE
        else "completed"
    )
    if status != r["status"] or (status == "completed" and n != r["requested_steps"]):
        raise ValueError("Incorrect stop status")
    u, v = r["seated_phases"]
    same(first[1:4], phases(t) + PERIODS * np.array([0, u, v - u]))
    same(first[4:7], np.zeros(3) if q.cold else ideal)
    same(first[7:11], 0)
    dt = n * t.dt
    same(r["elapsed_ps"], dt)
    delta = last[1:4] - first[1:4]
    travel = delta / PERIODS
    same(r["travel_pitches"], travel)
    same(r["output_turns"], delta[2] / math.tau)
    same(r["throughput"], delta[2] / (dt * ideal[2]))
    same(r["late_throughput"], (last[3] - r["halfway_rad"]) / ((n - n // 2) * t.dt * ideal[2]))
    if abs(travel[0]) > 1e-9:
        same(r["ratios"], [-travel[1] / travel[0], travel[2] / travel[0]])
    elif r["ratios"] != [None, None]:
        raise ValueError("Invalid ratios for stalled input")
    ke = 0.5 * np.asarray(r["inertias_ev_ps2"]) * np.array([first[4:7], last[4:7]]) ** 2
    same(r["kinetic_ev"], ke)
    changes = r["changes"]
    same(changes["rotation_ev"], ke[1] - ke[0])
    same(changes["contact_ev"], (last - first)[[11, 18]])
    same(changes["slide_ev"], 0.5 * mass * last[8] ** 2)
    same(changes["spring_ev"], 0.5 * spring * last[7] ** 2)
    stored = math.fsum(
        (*changes["rotation_ev"], *changes["contact_ev"], changes["slide_ev"], changes["spring_ev"])
    )
    same(stored, r["delta_energy_ev"])
    same(r["net_work_ev"], r["torque_pn_nm"] * delta[0] / EV_TO_PN_NM)
    positive = r["positive_work_ev"]
    if not positive >= max(0, r["net_work_ev"] - 1e-8):
        raise ValueError("Motor work undercounted")
    loss = last[9] + last[10]
    same(last[9:11], [r["load_work_ev"], r["mount_heat_ev"]])
    error = r["net_work_ev"] - loss - stored
    same(r["energy_error_ev"], error)
    same(r["energy_error_fraction"], abs(error) / max(positive, loss, abs(stored), 1e-8))
    cost = positive + max(0, -stored)
    if status == "completed" and cost > 1e-10:
        same(r["delivery_fraction"], last[9] / cost)
    elif r["delivery_fraction"] is not None:
        raise ValueError("Undelivered motion given a score")


def stats(rows):
    n = len(rows)
    return dict(
        trials=n,
        passes=sum(r["admissible"] for r in rows),
        delivery=math.fsum(r["credit"] for r in rows) / n,
        failures=dict(Counter(k for r in rows for k in r["failures"])),
    )


def by_arm(records):
    arms = defaultdict(list)
    for r in records:
        arms[jobs.choice(r)].append(r)
    return [
        dict(setting=i, gain=g, **stats([r["result"] for r in rows]))
        for (i, g), rows in arms.items()
    ]


def compare(records, cfg):
    arms = defaultdict(dict)
    for r in records:
        index = r["trial"]["case"]
        case = arms[jobs.choice(r)]
        if index in case:
            raise ValueError("Repeated observation")
        case[index] = r
    if len(arms) != 2 or min(arms)[0] != 0:
        raise ValueError("Expected control and selected design")
    ref, chosen = (arms[k] for k in sorted(arms))
    groups = defaultdict(list)
    subset = defaultdict(list)
    pairs = Counter()
    delta = []
    common = []
    for i in range(32):
        a, b = ref[i], chosen[i]
        ta, tb = a["trial"], b["trial"]
        if (
            ta["request"] != tb["request"]
            or ta["dt"] != tb["dt"]
            or ta["condition"] != tb["condition"]
        ):
            raise ValueError("Unpaired control")
        u, v = a["result"], b["result"]
        pairs[
            ("both" if u["admissible"] else "selected")
            if v["admissible"]
            else ("control" if u["admissible"] else "neither")
        ] += 1
        value = v["credit"] - u["credit"]
        delta.append(value)
        if u["admissible"] and v["admissible"]:
            common.append(value)
        groups[ta["condition"], ta["request"]["start"]].append(value)
        subset[ta["condition"]].extend([a, b])
    if len(groups) != 12 or sorted(map(len, groups.values())) != [2] * 8 + [4] * 4:
        raise ValueError("Wrong load and tooth distribution")
    spec = cfg["test"]
    rng = np.random.default_rng(spec["resample_seed"])
    means = np.zeros(spec["resamples"])
    for name in sorted(groups):
        group = np.asarray(groups[name])
        samples = rng.integers(0, len(group), size=(len(means), len(group)))
        means += group[samples].sum(axis=1) / len(delta)
    return dict(
        arms=by_arm(records),
        by_command={k: by_arm(v) for k, v in subset.items()},
        pair_counts=dict(pairs),
        delta=math.fsum(delta) / len(delta),
        interval=np.quantile(means, [0.05, 0.95]).tolist(),
        common_delta=math.fsum(common) / len(common) if common else None,
    )


def flatten(item):
    t = item["trial"]
    r = item["result"]
    d = t["layout"]
    row = {k: v for k, v in t.items() if k not in ("request", "layout")}
    row.update(**t["request"])
    for name, columns in (
        ("edits", "a b c"),
        ("spans", "span_ab span_bc"),
        ("shifts", "shift_ab shift_bc"),
        ("clocks", "clock_ab clock_bc"),
    ):
        row.update(zip(columns.split(), d[name], strict=True))
    row.update(wheel=d["wheel"], failures=" ".join(r["failures"]))
    for k in (
        "status",
        "steps",
        "atoms",
        "torque_pn_nm",
        "ideal_work_ev",
        "output_turns",
        "throughput",
        "late_throughput",
        "min_r_over_sigma",
        "peak_phase_teeth",
        "peak_reaction_nn",
        "positive_work_ev",
        "net_work_ev",
        "load_work_ev",
        "mount_heat_ev",
        "delta_energy_ev",
        "energy_error_ev",
        "energy_error_fraction",
        "delivery_fraction",
        "admissible",
        "credit",
    ):
        row[k] = r.get(k)
    for key, names in (
        ("travel_pitches", "travel_a travel_b travel_c"),
        ("peaks_nn", "driver_nn middle_nn output_nn"),
        ("tracking", "phase_ab phase_bc phase_total"),
        ("clearances", "clear_ab clear_bc"),
    ):
        keys = names.split()
        row.update(zip(keys, r.get(key, [None] * len(keys)), strict=True))
    row["contact_error"] = item["contact"]["max_difference"] if item["contact"] else None
    row["trial_digest"] = jobs.fingerprint(item)
    return row


def summarize(archive, doc, stock=None):
    cfg = jobs.protocol()
    layouts = jobs.menu(cfg, doc)
    source = archive["nominal"]["plan"]["source"]
    if (
        source["plan"] != jobs.LOCK
        or source["screen"] != jobs.fingerprint(doc)
        or any(len(x) != 64 for x in source["kernels"].values())
    ):
        raise ValueError("Changed plan or screen")
    if (
        jobs.fields.parts.LIBRARY.exists()
        and fi.LIBRARY.exists()
        and source["sources"] != jobs.header(doc)["sources"]
    ):
        raise ValueError("Changed simulation sources")
    summary = dict(screen=source["screen"], plan=source["plan"], measurements={}, trials=0, steps=0)
    history = {}
    flat = []
    if tuple(archive) != jobs.STAGES[: len(archive)]:
        raise ValueError("Missing stage")
    for stage, part in archive.items():
        schedule = jobs.expected(cfg, layouts, stage, history)
        if part["plan"] != jobs.stage_plan(source, history, schedule) or part[
            "sha256"
        ] != jobs.fingerprint(part["rows"]):
            raise ValueError("Different trial schedule or results")
        history[stage] = rows = part["rows"]
        for t, item in zip(schedule, rows, strict=True):
            check(t, item, stock)
            flat.append(flatten(item))
        summary["trials"] += len(rows)
        summary["steps"] += sum(m["result"]["steps"] for m in rows)
        summary["measurements"][stage] = part["sha256"]
        if stage == "test":
            summary[stage] = {
                str(dt): compare([r for r in rows if r["trial"]["dt"] == dt], cfg)
                for dt in cfg["test"]["dt_ps"]
            }
            n = len(rows) // 2
            summary["decision_changes"] = sum(
                r["result"]["admissible"] != q["result"]["admissible"]
                for r, q in zip(rows[:n], rows[n:], strict=True)
            )
        else:
            nxt = jobs.STAGES[jobs.STAGES.index(stage) + 1]
            summary[stage] = dict(
                arms=by_arm(rows),
                next=[list(x) for x in jobs.next_options(cfg, layouts, nxt, history)],
            )
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(flat[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flat)
    return summary, buf.getvalue().encode("utf8")


def analyze(folder, out, screen, through, verify, stock):
    doc = jobs.screen.replay(screen)
    path = out / ARCHIVE
    if verify:
        raw = json.loads(gzip.decompress(path.read_bytes()))
    else:
        stages = jobs.STAGES[: jobs.STAGES.index(through) + 1]
        raw = {k: jobs.read(folder / (k + ".json")) for k in stages}
    summary, table = summarize(raw, doc, stock)
    if not verify:
        out.mkdir(exist_ok=True, parents=True)
        with path.open("wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as g:
            g.write(json.dumps(raw, allow_nan=False, separators=(",", ":")).encode())
        (out / TABLE).write_bytes(table)
    summary.update(archive_sha256=digest(path), csv_sha256=digest(out / TABLE))
    if not verify:
        atomic_json(out / RECEIPT, summary)
    if jobs.read(out / RECEIPT) != summary or table != (out / TABLE).read_bytes():
        raise ValueError("Cannot reconstruct motion report")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--screen", type=Path, default=Path("reports"))
    p.add_argument("--snapshot", type=Path, default=jobs.fields.PARENT)
    p.add_argument("--root", type=Path, default=jobs.RUNS)
    p.add_argument("--through", choices=jobs.STAGES, default="test")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--contacts", action="store_true", help="Rebuild the sites and recompute all peak contacts"
    )
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.snapshot, a.root)):
        p.error("Keep reports separate from input measurements")
    stock = jobs.fields.Stock(a.snapshot) if a.contacts else None
    d = analyze(a.root, a.out, a.screen, a.through, a.verify, stock)
    print(d["trials"], d["steps"], d.get("decision_changes"))
    if "test" in d:
        for dt, r in d["test"].items():
            print(dt, r["delta"], r["interval"], r["pair_counts"])
