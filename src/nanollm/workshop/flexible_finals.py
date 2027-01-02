"""Build and reproduce signed AIREBO solves without changing the frozen calibration."""

from __future__ import annotations

import gzip
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import brake_transfer as two
from atompile import eight_results as eight
from atompile import flexible_finals as q
from atompile.fetch import digest

from . import flexible_forces as forces
from . import mesh_trials as t

d, pair, scan = t.d, t.pair, t.scan
encode = q.d.encode
ROOT = Path("runs/flexible-finals")
STAGES = ("measure", "repeat", "audit", "recheck")


def stamp():
    return dict(
        scoring=digest(Path(q.__file__)),
        measurement=digest(Path(__file__)),
        forces=digest(Path(forces.__file__)),
    )


def inputs(library=None):
    cfg = q.settings()
    src = d.read(pair.PILOT)["source"]
    if (
        any(cfg[k] != src[k] for k in ("binary", "potential", "lammps"))
        or t.DRAWINGS != q.REFERENCES
        or t.settings()["load_pN_nm"] != q.LOAD
    ):
        raise ValueError("Wrong calibration")
    if library is not None:
        doc, info = t.context(cfg["sources"][str(q.OLD)], library)
        if len(doc["cases"]) != 1024 or info != d.read(q.CONTROL)["inputs"]:
            raise ValueError("Different measured installation")
    drawings, records = q.historical(cfg)
    return drawings, records


def geometry(name):
    mesh, fields = scan.p.assembly(q.wheel(name))
    a, b = mesh.driver, mesh.follower
    if (
        fields["name"] != name
        or fields["mass_mDa"] != scan.m.MASS
        or len(a.atoms) + len(b.atoms) != q.SITES
        or fields["driver"] != d.f.signature(a)
        or fields["follower"] != d.f.signature(b)
    ):
        raise ValueError("Wrong atom list or mass")
    return mesh, dict(
        driver=fields["driver"],
        follower=fields["follower"],
        driver_atoms=len(a.atoms),
        follower_atoms=len(b.atoms),
        pair_mDa=fields["mass_mDa"],
    )


def seats(names, reverse=False):
    """Recompute the same 32 independent angles in each pass, reordering before bisection."""
    results = {}
    indices = q.PHASES[::-1] if reverse else q.PHASES
    for w in reversed(names) if reverse else names:
        mesh, _ = geometry(w)
        for lo in range(0, len(indices), scan.BATCH):
            batch = indices[lo : lo + scan.BATCH]
            pairs = scan.portion(mesh, np.asarray(batch, dtype=np.float64) / 16, True)
            for i, readings in zip(batch, pairs, strict=True):
                for sign, row in zip((1, -1), readings, strict=True):
                    scan.checked(row)
                    results[w, i, sign] = dict(zip(scan.FIELDS, row, strict=True))
    return results


def cases(roles, rigid, reference):
    found = []
    for basic in q.grid(roles):
        key = basic["drawing"], basic["index"], basic["sign"]
        row = rigid[key]
        old = reference.get(key)
        if old is not None:
            if encode(row) != encode(old["record"]["rigid"]):
                raise ValueError("Different historical seat")
        elif basic["drawing"] in q.REFERENCES:
            raise ValueError("Missing reference")
        found.append(dict(**basic, rigid=row, source_key=old["key"] if old else None))
    if len(found) != len(rigid):
        raise ValueError("Different number of seats")
    return found


def plan(two_pin, eight_pin, *, reverse=False):
    ref, old = inputs()
    layout, branch, _ = two.read_fine(two_pin)
    if layout != two.locked(branch["selection"], deep=True):
        raise ValueError("Changed shortlist")
    final = eight.locked(eight_pin, deep=True)
    roles = q.nominations(branch["nominations"], final["nominations"])
    names = q.drawings(roles)
    rows = {w: geometry(w)[1] for w in names}
    if any(rows[w] != v for w, v in ref.items()):
        raise ValueError("Reference geometry changed")
    starts = cases(roles, seats(names, reverse), old)
    return dict(
        version="flexible-finals-plan-1",
        protocol=q.PIN,
        sources=stamp(),
        two=two_pin,
        eight=eight_pin,
        roles=roles,
        drawings=rows,
        cases=starts,
    )


def register(args):
    repeat = args.stage == "review"
    doc = plan(args.two, args.eight, reverse=repeat)
    if not repeat and (q.PLAN.exists() or q.PLAN.is_symlink()):
        raise ValueError("Use an unused path")
    d.f.budget(q.PLAN.parent, args.output_reserve_gb, 2_000_000)
    scan.write_once(q.PLAN, encode(doc), repeat)
    print(len(doc["cases"]), doc["roles"], digest(q.PLAN), flush=True)


def locked(pin, library=None):
    doc = q.d.read(q.PLAN, pin, q.LIMIT)
    ref, old = inputs(library)
    roles = doc["roles"]
    if (
        doc["version"] != "flexible-finals-plan-1"
        or doc["sources"] != stamp()
        or doc["protocol"] != q.PIN
        or doc["two"] != digest(two.OUT)
        or doc["eight"] != digest(eight.e.RESULTS)
        or set(doc["drawings"]) != set(q.drawings(roles))
        or any(doc["drawings"][w] != v for w, v in ref.items())
    ):
        raise ValueError("Plan no longer matches the experiment")
    for case, key in zip(doc["cases"], q.grid(roles), strict=True):
        if encode(key) != encode({k: case[k] for k in key}):
            raise ValueError("Invalid launch key")
        scan.checked([case["rigid"][v] for v in scan.FIELDS])
        item = old.get((case["drawing"], case["index"], case["sign"]))
        if item is None:
            if case["source_key"] is not None or case["drawing"] in q.REFERENCES:
                raise ValueError("Unexpected reference")
        elif item["key"] != case["source_key"] or case["rigid"] != item["record"]["rigid"]:
            raise ValueError("Changed reference")
    return doc, old


def control(library, *, solve=False):
    original, known = inputs(library)
    roles = dict(learned=q.UNIFORM, search=q.INDEXED, league=None, local=None)
    if {w: geometry(w)[1] for w in q.REFERENCES} != original:
        raise ValueError("Different control drawings")
    a = cases(roles, seats(q.REFERENCES), known)
    b = cases(roles, seats(q.REFERENCES, True), known)
    if encode(a) != encode(b):
        raise ValueError("Changed seat under reversal")
    print("Exact reference seats", len(a), q.d.stamp(a), flush=True)
    if solve:
        sim = pair.Simulator.local()
        for index in (0, 2):
            i = index * 4
            case = d.read(t.PLAN)["cases"][i]
            expected = t.read(t.RAW)[i]
            record, raw = forces.measure(
                sim, library, case["drawing"], case["turn"], case["sign"], case["rigid"]
            )
            t.validate(case, record, raw)
            check = forces.audit(sim, library, record, raw)
            if encode(dict(key=case["key"], record=record, check=check)) != encode(expected):
                raise ValueError("Control solve or audit mismatch")
            print(case["key"], record["stop"], record["state"], flush=True)


def execute(job):
    root, stage, case, library, reserve = job
    folder = root / case["key"]
    if folder.is_symlink() or case["source_key"] is not None or stage not in STAGES:
        raise ValueError("Invalid flexible trial")
    if stage == "measure":
        folder.mkdir(exist_ok=True)
    elif not folder.is_dir():
        raise ValueError("Missing prior state")
    d.f.budget(folder, reserve, 1_500_000)

    def write(name, body, verify=False):
        scan.write_once(folder / name, body, verify)

    sim = pair.Simulator.local()
    if stage in ("measure", "repeat"):
        if stage == "repeat" or not (folder / "row.json").exists():
            row, raw = forces.measure(
                sim, library, case["drawing"], case["turn"], case["sign"], case["rigid"]
            )
            t.validate(case, row, raw)
            if raw is not None:
                write("state.bin", raw, stage == "repeat")
            write("row.json", encode(row), stage == "repeat")
        t.read_case(root, case)
    if stage != "measure":
        row, raw = t.read_case(root, case)
        marker = encode(dict(row=digest(folder / "row.json"), state=row["state"]))
        write("repeat.json", marker, stage != "repeat")
        if stage in ("audit", "recheck"):
            check = forces.audit(sim, library, row, raw)
            write("audit.json", encode(check), stage == "recheck")
            if stage == "recheck":
                write("confirmed.json", encode(dict(audit=digest(folder / "audit.json"))))
                t.final(root, case, q.SITES)
    return case["key"]


def setup(pin):
    return dict(plan=pin, protocol=q.PIN, setup=d.read(pair.PILOT)["source"], runner=stamp())


def run(args):
    root, stage = args.root, args.stage
    if root.is_symlink() or stage not in STAGES or not 1 <= args.workers <= 12:
        raise ValueError("Wrong stage, workers or work folder")
    doc, _ = locked(args.plan, args.library)
    rows = [c for c in doc["cases"] if c["source_key"] is None]
    if stage == "measure":
        root.mkdir(exist_ok=True, parents=True)
    d.f.budget(
        root, args.reserve_gb, len(rows) * 720_000 + 2_000_000 if stage == "measure" else 8_000_000
    )
    scan.write_once(root / "setup.json", encode(setup(args.plan)), stage != "measure")
    if stage in ("repeat", "recheck"):
        rows.reverse()
    tasks = [(root, stage, c, args.library, args.reserve_gb) for c in rows]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, (c, name) in enumerate(zip(rows, pool.map(execute, tasks), strict=True), 1):
            if c["key"] != name:
                raise ValueError("Wrong endpoint order")
            if i % 4 == 0 or i == len(rows):
                print(stage, i, "of", len(rows), name, flush=True)


def report(doc, pin, new, old, archive):
    cases = [c for c in doc["cases"] if c["source_key"] is None]
    checked = t.checked(new, dict(cases=cases, drawings=doc["drawings"]))
    metrics = q.summarize(doc, new, old, t.settings())
    results = [r for r in new if r["record"]["stop"] is None]
    return dict(
        version="flexible-finals-1",
        inputs=setup(pin),
        archive=archive,
        payload=q.d.stamp(new),
        measured=checked,
        replayed=len(new),
        audited=len(results),
        rechecked=len(results),
        max_difference_pN_nm=max((r["check"]["error_pN_nm"] for r in results), default=None),
        returned_evaluations=sum(r["record"]["solver"]["evaluations"] for r in results),
        **metrics,
    )


def collect(args):
    write = args.stage == "pack"
    if args.stage not in ("pack", "verify", "check"):
        raise ValueError("Wrong archive mode")
    doc, old = locked(args.plan, args.library if args.stage != "check" else None)
    if write and any(p.exists() or p.is_symlink() for p in (q.REPORT, q.RAW)):
        raise ValueError("Use fresh output paths")
    if args.stage == "check":
        if encode(doc) != encode(plan(doc["two"], doc["eight"], reverse=True)):
            raise ValueError("Changed selection or starting seats")
        new = t.read(q.RAW)
    else:
        tasks = [c for c in doc["cases"] if c["source_key"] is None]
        new = t.complete(args.root, dict(cases=tasks, drawings=doc["drawings"]), setup(args.plan))
    payload = encode(new)
    if len(payload) > q.LIMIT:
        raise ValueError("Oversized flexible report")
    data = report(doc, args.plan, new, old, None)
    if write:
        d.f.budget(q.REPORT.parent, args.output_reserve_gb, q.LIMIT)
        scan.write_once(q.RAW, gzip.compress(payload, mtime=0), False)
    if encode(t.read(q.RAW)) != payload:
        raise ValueError("Lost observation")
    data["archive"] = digest(q.RAW)
    scan.write_once(q.REPORT, encode(data), not write)
    print(
        data["requests"], data["new"], data["reused"], data["endpoints"], data["results"]["success"]
    )
    print(q.REPORT, digest(q.REPORT), digest(q.RAW))
    return data
