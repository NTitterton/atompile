"""Score the same 4:1 installations after changing one initial condition at a time."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path

import starting_speed as study

from atompile.fetch import atomic_json, digest

base = study.base
REPORT = "starting-speed.json"
TABLE = "starting-speed.csv"
ARCHIVE = "starting-speed-runs.json.gz"
COLUMNS = (
    "status",
    "steps",
    "initial_phase_teeth",
    "admissible",
    "throughput",
    "late_throughput",
    "peak_reaction_nn",
    "min_r_over_sigma",
    "peak_phase_teeth",
    "positive_work_ev",
    "load_work_ev",
    "delta_energy_ev",
    "mount_heat_ev",
    "energy_error_fraction",
)


def cost(m):
    """Charge spin-up, retain every final kinetic joule in the drive, and allow no recovery."""
    if m["status"] == "unseated":
        return None, None
    rate = 0.0 if m["cold"] else m["target_driver_rad_ps"]
    spin = (
        0.5
        * rate**2
        * (m["driver_inertia_ev_ps2"] + m["follower_inertia_ev_ps2"] * m["ratio"] ** 2)
    )
    other = m["delta_energy_ev"] - m["delta_driver_ev"] - m["delta_follower_ev"]
    charge = m["positive_work_ev"] + spin + max(0.0, -other)
    if charge + 1e-8 < m["positive_work_ev"] + max(0, -m["delta_energy_ev"]):
        raise ValueError("Negative final kinetic energy")
    return spin, charge


def flatten(key, r):
    dt, load, seat, start, i = key
    m = r["run"]
    late = m.get("late_throughput")
    spin, charge = cost(m)
    return dict(
        index=i,
        dt_ps=dt,
        load_pn_nm=load,
        seating=seat,
        speed=start,
        **{name: m.get(name) for name in COLUMNS},
        failures=" ".join(m["failures"]),
        initial_contact_ev=r.get("initial_contact_ev"),
        spin_ev=spin,
        full_cost_ev=charge,
        stalled=late is not None and abs(late) < 0.01,
        delivery=base.drive.value(m),
        including_spin=m["load_work_ev"] / charge if m["admissible"] else 0.0,
    )


def aggregate(rows):
    counts = Counter(f for r in rows for f in r["failures"].split())
    return dict(
        passed=sum(int(r["admissible"]) for r in rows),
        indices=[r["index"] for r in rows if r["admissible"]],
        failures=dict(counts),
        stalls=sum(r["stalled"] for r in rows),
        delivery=base.audit.avg(r["delivery"] for r in rows),
        including_spin=base.audit.avg(r["including_spin"] for r in rows),
    )


def pair(left, right):
    cases = list(zip(left, right, strict=True))
    if any(a["index"] != b["index"] for a, b in cases):
        raise ValueError("Unmatched installations")
    return dict(
        n=len(cases),
        gained=sum(int(a["admissible"] and not b["admissible"]) for a, b in cases),
        lost=sum(int(b["admissible"] and not a["admissible"]) for a, b in cases),
        difference=base.audit.avg(a["delivery"] - b["delivery"] for a, b in cases),
        including_spin=base.audit.avg(a["including_spin"] - b["including_spin"] for a, b in cases),
    )


def summarize(cfg, records):
    """Recheck the distinct handoff states and each stored motion before scoring."""
    plan = records["plan"]
    base.audit.source_checks(cfg, plan, "development")
    code = {
        **study.fb.sources(),
        **{p.name: digest(p) for p in (Path(study.__file__), Path(study.energy.__file__))},
    }
    if (
        plan["plan"] != digest(study.PLAN)
        or plan["reference"] != digest(study.WINNER)
        or {k: v for k, v in plan["controller"].items() if k != "_governor.so"} != code
        or not re.fullmatch("[0-9a-f]{64}", plan["controller"]["_governor.so"])
        or plan["order"] != study.fingerprint([study.contract(j) for j in study.tasks(cfg)])
        or records["sha256"] != study.fingerprint(records["rows"])
    ):
        raise ValueError("Changed protocol, code or input")
    cells = {}
    for job, row in zip(study.tasks(cfg), records["rows"], strict=True):
        study.check(job, row, cfg["feedback"])
        seat, (_, i, t) = job
        for start, r in zip(cfg["starts"], row["starts"], strict=True):
            key = (t.dt, t.request().loads[0], seat, start, i)
            cells[key] = flatten(key, r)
    levels = [cfg[k] for k in ("steps_ps", "loads", "contacts", "starts")]
    order = list(product(*levels))
    panel = {k: [cells[*k, i] for i in range(cfg["n"])] for k in order}
    if len(cells) != 144 or any(r["including_spin"] > r["delivery"] + 1e-9 for r in cells.values()):
        raise ValueError("Incomplete or inconsistent charges")
    groups = [
        dict(dt_ps=k[0], load_pn_nm=k[1], seating=k[2], speed=k[3], **aggregate(panel[k]))
        for k in order
    ]
    step = [
        pair(panel[levels[0][1], *cond], panel[levels[0][0], *cond])
        for cond in product(*levels[1:])
    ]
    contrasts = []
    for dt in cfg["steps_ps"]:
        for j, name in enumerate(
            ("negative_minus_positive", "loaded_minus_free", "moving_minus_rest"), 1
        ):

            def arm(value, dt=dt, j=j):
                return [r for k in order if k[0] == dt and k[j] == value for r in panel[k]]

            contrasts.append(
                dict(dt_ps=dt, contrast=name, **pair(arm(levels[j][1]), arm(levels[j][0])))
            )
    result = dict(
        config=cfg,
        context=study.fingerprint(plan),
        data=records["sha256"],
        trials=len(cells),
        steps=sum(r["steps"] for r in cells.values()),
        groups=groups,
        effects=contrasts,
        refinement=step,
        changed=sum(r["gained"] + r["lost"] for r in step),
        max_contact_difference=max(
            e.get("contact_error", 0.0) for r in records["rows"] for e in r["starts"]
        ),
    )
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(next(iter(cells.values()))), lineterminator="\n")
    w.writeheader()
    w.writerows(cells.values())
    return result, f.getvalue().encode()


def verify(folder):
    expected = base.read(folder / REPORT)
    records = json.loads(gzip.decompress((folder / ARCHIVE).read_bytes()))
    measured, data = summarize(study.settings(), records)
    if data != (folder / TABLE).read_bytes() or expected != dict(
        **measured, csv=digest(folder / TABLE), archive=digest(folder / ARCHIVE)
    ):
        raise ValueError("Changed starting-speed report")
    return expected


def save(folder, raw):
    cfg = study.settings()
    plan = study.protocol(cfg)
    source = raw / study.fingerprint(plan)
    if base.read(source / "plan.json") != plan:
        raise ValueError("Different integration")
    rows = []
    for job in study.tasks(cfg):
        p = base.read(source / (study.fingerprint(study.contract(job)) + ".json"))
        if p["context"] != source.name or p["sha256"] != study.fingerprint(p["row"]):
            raise ValueError("Changed trial or provenance")
        rows.append(p["row"])
    records = dict(plan=plan, rows=rows, sha256=study.fingerprint(rows))
    result, data = summarize(cfg, records)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TABLE).write_bytes(data)
    with (
        (folder / ARCHIVE).open("wb") as f,
        gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="", compresslevel=6) as g,
    ):
        g.write(json.dumps(records, separators=(",", ":"), allow_nan=False).encode())
    atomic_json(
        folder / REPORT,
        dict(**result, csv=digest(folder / TABLE), archive=digest(folder / ARCHIVE)),
    )
    return verify(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--raw", type=Path, default=study.RUNS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report = verify(a.out) if a.verify else save(a.out, a.raw)
    print(report["trials"], "trials", report["steps"], "steps", report["changed"], "changed grades")
