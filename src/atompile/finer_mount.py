"""Measure the sensitivity of signed starts to halving the integration step again."""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from . import split_tolerance as previous
from .fetch import digest

encode = previous.encode
design = previous.mount
drive = previous.drive
feedback = drive.control
base, fb = drive.base, feedback.fb
CONFIG = Path("configs/finer-mount.json")
PIN = "251b024d18d8bea00e5ca830564baad506af929644d66f747ccfdef54b482151"
MANIFEST = "2b61a5f8cf3a8ff12860ee2556aa3b61ff53e3669bc1b9dedd2f845c8ccce598"
OUT = Path("reports/finer-mount.json")
RAW = OUT.with_suffix(".json.gz")
SPANS = ("minus", "chosen", "plus")
WHEELS = design.WHEELS
DIRECTIONS = drive.DIRECTIONS
STEPS = (*drive.STEPS, "0.625fs")
DT = {"5fs": 0.005, "1.25fs": 0.00125, "0.625fs": 0.000625}
FINE = STEPS[-1]
CONTROLS = ((design.CHILD, "plus", 0, DIRECTIONS[1]), (design.PARENT, "chosen", 1, DIRECTIONS[0]))
TRIES = tuple(product(WHEELS, SPANS, range(16), DIRECTIONS))
STARTS = tuple(product(range(16), DIRECTIONS))


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed finer-mount protocol")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        tuple(cfg["wheels"]) != WHEELS
        or tuple(cfg["arms"]) != SPANS
        or tuple(cfg["directions"]) != DIRECTIONS
        or cfg["controls"] != list(map(list, CONTROLS))
        or cfg["manifest"] != MANIFEST
        or cfg["additional_fs"] / 1000 != DT[FINE]
        or tuple(x / 1000 for x in cfg["previous_fs"]) != tuple(DT[s] for s in STEPS[:-1])
        or len(TRIES) != cfg["attempts"]
        or 192 * 3 * round(672 / DT[FINE]) != cfg["limit_steps"]
        or 192 * round(84 / DT[FINE]) != cfg["controller_steps"]
    ):
        raise ValueError("Changed schedule or settings")
    return cfg


def key(row):
    return row["drawing"], row["arm"], row["position"], row["direction"]


def source(original, step):
    """Keep the clock, rigid inertias, brake, direction and controller times fixed."""
    if (
        step not in DT
        or original["step"] != (step if step != FINE else "1.25fs")
        or key(original) not in TRIES
    ):
        raise ValueError("Choose the original setting or halve the finer step")
    src = json.loads(original["settings_json"])
    dt = DT[step]
    if (
        original["profile"] != "every2"
        or original["windows"] != 3
        or src["dt_ps"] != DT[original["step"]]
        or src["requested_steps"] * src["dt_ps"] != 672
        or abs(src["torque_pn_nm"]) != 535
        or src["ratio"] != 0.5
        or src["cold"] is not True
        or src["request"] != dict(support_nn=8, scale=1.0, loads=[2 * src["torque_pn_nm"]])
    ):
        raise ValueError("Wrong dimensions or motor")
    return dict(src, dt_ps=dt, requested_steps=round(672 / dt))


def decisions(dt, steps, travel):
    """Audit causal samples, then recover the motor ledger using directional travel."""
    if dt not in DT.values() or type(steps) is not int or not 1 <= steps <= round(672 / dt):
        raise ValueError("Wrong startup time")
    stride = round(0.5 / dt)
    cutoff = round(84 / dt)
    if stride * dt != 0.5 or cutoff != stride * fb.SAMPLES:
        raise ValueError("Unexpected update clock")
    pieces = [min(stride, steps - i) for i in range(0, min(steps, cutoff), stride)]
    if steps > cutoff:
        pieces.append(steps - cutoff)
    if (
        len(travel) != len(pieces)
        or travel[0][:2] != [0, 0]
        or any(len(t) != 5 or not all(map(base.real, t)) or min(t[3:]) < 0 for t in travel)
    ):
        raise ValueError("Incomplete motor ledger")
    scheduled = feedback.sparse.scheduled("every2", None, travel)
    rotations = []
    delivered = []
    positive = []
    impulse = []
    for i, ((_, _, g, x, b), length) in enumerate(zip(travel, pieces, strict=True)):
        if g != (scheduled[i] if i < fb.SAMPLES else fb.CAP):
            raise ValueError("Unexpected motor command")
        rotations.append(x - b)
        delivered.append((x - b) * g / fb.CAP)
        positive.append(x * g / fb.CAP)
        impulse.append(length * g / fb.CAP)
    return dict(
        advance=math.fsum(rotations),
        net=math.fsum(delivered) * 535 / fb.EV,
        positive=math.fsum(positive) * 535 / fb.EV,
        impulse=math.fsum(impulse) * dt * 535,
    )


def limits(value):
    """Recompute the registered gates from each recorded interval, including supply."""
    spent = value["positive_work_ev"] + max(0.0, -value["delta_energy_ev"])
    out = value["load_work_ev"]
    delta = value["delta_energy_ev"]
    error = value["net_work_ev"] - out - delta
    balance = abs(error) / max(1e-8, value["positive_work_ev"], out, abs(delta))
    done = value["status"] == "completed"
    ratio = value["ratio_fraction"]
    fraction = out / spent if spent > 1e-10 and done else None
    for k, v in [
        ("energy_error_ev", error),
        ("energy_error_fraction", balance),
        ("delivery_fraction", fraction),
    ]:
        fb.close(value[k], v)
    gates = dict(
        completed=done,
        ratio=ratio is not None and abs(ratio - 1) <= 0.05,
        throughput=0.8 <= value["throughput"] <= 1.2,
        settled=0.9 <= value["late_throughput"] <= 1.1,
        support=value["peak_reaction_nn"] <= 8,
        clearance=value["min_r_over_sigma"] >= 0.68,
        phase=value["peak_phase_teeth"] <= 0.3,
        energy=balance <= 0.005
        and fraction is not None
        and 0 <= fraction <= 1 + 2 * balance + 1e-8,
    )
    failed = [k for k, v in gates.items() if not v]
    if value["failures"] != failed or value["admissible"] is not (not failed):
        raise ValueError("Changed mechanical grade")
    return failed + (["supply"] if spent > 80 else [])


def interval(src, first, point, part, *, startup=False):
    m = part["result"]
    dt, n = src["dt_ps"], m["steps"]
    if type(n) is not int or not 1 <= n <= src["requested_steps"] or set(m) != base.METRICS:
        raise ValueError("Wrong interval or metrics")
    for pos in (first, point):
        base.boundary(pos, src)
    status = (
        "slipped" if abs(point[13]) > 0.45 else "collision" if point[12] < 0.62 else "completed"
    )
    if (
        m["status"] != status
        or (status == "completed" and n != src["requested_steps"])
        or point[5] < first[5]
        or any(type(v) is float and not math.isfinite(v) for v in m.values())
    ):
        raise ValueError("Inconsistent termination or brake work")
    motor = src["torque_pn_nm"]
    sign = math.copysign(1, motor)
    elapsed = n * dt
    shift = point[1] - first[1]
    travel = point[2] - first[2]
    if startup:
        moves = decisions(dt, n, part["travel"])
        fb.close(moves["advance"], sign * shift)
        fb.close(moves["impulse"], part["impulse_pN_nm_ps"])
        fb.close(part["peak"]["time_ps"], part["peak"]["step"] * dt)
        for name, i in [("driver_rad_ps", 3), ("follower_rad_ps", 4), ("contact_eV", 6)]:
            fb.close(part["end"][name], point[i])
        net, positive = moves["net"], moves["positive"]
        last = travel - part["end"]["mid_follower_turns"] * math.tau
    else:
        mid = part["midpoint"]
        for item in ("midpoint", "peak", "fastest", "closest", "largest_phase"):
            pos = part[item]
            base.boundary(pos, src)
            if not first[0] <= pos[0] <= point[0] or not first[5] <= pos[5] <= point[5]:
                raise ValueError("Sample outside the current interval")
        fb.close(part["closest"][12], m["min_r_over_sigma"])
        fb.close(abs(part["largest_phase"][13]), m["peak_phase_teeth"])
        fb.close(base.force(part["peak"]), m["peak_reaction_nn"])
        fb.close(mid[0], first[0] + (n // 2) * dt)
        last = point[2] - mid[2]
        net = motor * shift / fb.EV
        positive = net + 535 * part["backward_rad"] / fb.EV
        if part["backward_rad"] < 0:
            raise ValueError("Bad directional work")
    ideal = -src["target_driver_rad_ps"] * 0.5
    rotation = -travel / (shift * 0.5) if abs(shift * 0.5) > 1e-9 else None
    kinetic = [
        src[name + "_inertia_ev_ps2"] * (point[i] ** 2 - first[i] ** 2) / 2
        for name, i in (("driver", 3), ("follower", 4))
    ]
    change = math.fsum([*kinetic, point[6], -first[6]])
    fb.close(point[0] - first[0], elapsed)
    for name, v in dict(
        elapsed_ps=elapsed,
        load_work_ev=point[5] - first[5],
        driver_turns=shift / math.tau,
        follower_turns=travel / math.tau,
        delta_energy_ev=change,
        delta_driver_ev=kinetic[0],
        delta_follower_ev=kinetic[1],
        delta_contact_ev=point[6] - first[6],
        net_work_ev=net,
        positive_work_ev=positive,
        ratio_fraction=rotation,
        throughput=travel / (ideal * elapsed),
        late_throughput=last / (ideal * dt * (n - n // 2)),
    ).items():
        fb.close(m[name], v)
    return limits(m)


def grade(start, step, release, row):
    """Audit the same signs, limits and 672 ps intervals without assuming convergence."""
    src = source(start, step)
    if row is None or "intervals" in row:
        raise ValueError("No initial state for a previously seated, unchanged pair")
    seat = previous.shaft.seat(release)
    if (
        seat[0] is None
        or set(row) != {"initial", "startup", "boundary", "later", "trace", "commands"}
        or not previous.joined.valid(row["trace"])
        or len(row["later"]) > 2
    ):
        raise ValueError("Unexpected state or truncated history")
    first = row["initial"]
    if first[0] or first[1] or any(first[3:6]):
        raise ValueError("Wrong start")
    fb.close(first[13], seat[0])
    for i, j in ((6, 0), (12, 7)):
        if not math.isclose(first[i], seat[1][j], rel_tol=0, abs_tol=1e-7):
            raise ValueError("Mismatched release")
    head = row["startup"]
    if feedback.applied(head, row["later"], src["dt_ps"]) != row["commands"]:
        raise ValueError("Unverified drive commands")
    causes = []
    values = []
    for i, item in enumerate((head, *row["later"])):
        if i > 0 and values[-1]["status"] != "completed":
            raise ValueError("Restart after termination")
        end = row["boundary"] if i == 0 else item["end"]
        causes.append(interval(src, first, end, item, startup=(i == 0)))
        values.append(item["result"])
        first = end
    if len(values) < 3 and values[-1]["status"] == "completed":
        raise ValueError("Missing interval")
    ok = len(values) == 3 and not any(causes)
    return dict(
        ok=ok,
        steps=sum(m["steps"] for m in values),
        drive_steps=min(values[0]["steps"], round(84 / src["dt_ps"])),
        first_failure=next((j + 1 for j, x in enumerate(causes) if x), None),
        failed=causes,
        late=[m["late_throughput"] for m in values],
        work_eV=math.fsum(m["load_work_ev"] for m in values) / 3 if ok else 0.0,
    )


def inputs(db):
    """Audit the full original panel, and reconstruct the scores on the feedback subset."""
    cfg = settings()
    report = previous.replay(db)
    docs, pins = previous.joined.documents(db, previous.PLANS)
    if pins["test"] != cfg["parent_report"]:
        raise ValueError("Unexpected original measurements")
    seen = {}
    releases = {}
    old = {}
    controls = {}
    for start, t, s, _ in previous.shaft.records(db, previous.SPLIT):
        if start["arm"] == "step":
            continue
        case = key(start)
        k = (*case, start["step"])
        if k in seen:
            raise ValueError("Repeated reference")
        release, row = previous.shaft.recover(t, s)
        if releases.setdefault(case, release) != release:
            raise ValueError("Different release on the second grid")
        checked = grade(start, start["step"], release, row)
        fb.close(checked["work_eV"], t["credit_eV"])
        if checked["ok"] is not t["passed"] or checked["first_failure"] != t["failed_window"]:
            raise ValueError("Failed to reproduce a reference launch")
        seen[k] = start
        old[k] = checked
        if case in CONTROLS:
            controls[k] = row
    if len(controls) != 4 or set(old) != {(*c, t) for c, t in product(TRIES, STEPS[:-1])}:
        raise ValueError("Missing or extra settings")
    if report["decision"] != docs["test"]["decision"]:
        raise ValueError("Lost original decision")
    return seen, old, releases, controls


def panel(results, grids):
    """A signed start must work at every spacing and every specified setting."""
    if (
        not grids
        or not set(grids) <= set(STEPS)
        or len(set(grids)) != len(grids)
        or any(
            type(results.get((*key, t), {}).get("ok")) is not bool
            for key, t in product(TRIES, grids)
        )
    ):
        raise ValueError("Missing measurement or grid")
    totals = {}
    valid = {}
    for w in WHEELS:
        pay = {}
        for arm, j, s in product(SPANS, range(16), DIRECTIONS):
            per = [results[w, arm, j, s, t] for t in grids]
            if any(
                not base.real(x["work_eV"]) or x["work_eV"] < 0 or (not x["ok"] and x["work_eV"])
                for x in per
            ):
                raise ValueError("Unexpected credit")
            pay[arm, j, s] = min(x["work_eV"] for x in per) if all(x["ok"] for x in per) else None
        starts = {k for k in STARTS if all(pay[a, *k] is not None for a in SPANS)}
        valid[w] = starts
        totals[w] = dict(
            complete=[list(x) for x in STARTS if x in starts],
            count=len(starts),
            both=[j for j in range(16) if all((j, s) in starts for s in DIRECTIONS)],
            by_spacing={a: sum(pay[a, *k] is not None for k in STARTS) for a in SPANS},
            work_eV_kDa=math.fsum(x for x in pay.values() if x is not None)
            / 96
            * 1e6
            / design.MASS[w],
        )
    c, p = (valid[w] for w in WHEELS)
    return dict(
        steps=list(grids),
        scores=totals,
        lead=len(c) - len(p),
        common=[list(x) for x in sorted(c & p)],
        gained=[list(x) for x in sorted(c - p)],
        lost=[list(x) for x in sorted(p - c)],
    )


def compare(old, fine):
    if set(old) != {(*k, t) for k, t in product(TRIES, STEPS[:-1])} or set(fine) != set(TRIES):
        raise ValueError("Missing or extra measurement")
    all_rows = old | {(*k, FINE): v for k, v in fine.items()}
    initial = panel(old, STEPS[:-1])
    final = panel(all_rows, STEPS)
    recent = panel(all_rows, STEPS[1:])
    separate = {k: panel(all_rows, (k,)) for k in STEPS}
    patterns = {w: Counter() for w in WHEELS}
    changes = []
    for k in TRIES:
        b = [all_rows[*k, t] for t in STEPS]
        flag = "".join(str(int(v["ok"])) for v in b)
        patterns[k[0]][flag] += 1
        if flag not in ("111", "000"):
            changes.append(
                dict(
                    case=list(k),
                    pattern=flag,
                    late=[v["late"] for v in b],
                    failures=[v["failed"] for v in b],
                )
            )
    c, p = (final["scores"][w] for w in WHEELS)
    return dict(
        original=initial,
        all_three=final,
        last_two=recent,
        by_step=separate,
        primary=final["lead"] > 0,
        strict=final["lead"] > 0 and c["count"] == 32 and c["work_eV_kDa"] > p["work_eV_kDa"],
        changes=changes,
        patterns={k: dict(v) for k, v in patterns.items()},
        changed_first=sum(a["pattern"][0] != a["pattern"][1] for a in changes),
        changed_last=sum(a["pattern"][1] != a["pattern"][2] for a in changes),
    )
