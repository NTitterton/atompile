"""Solve 64 signed positions on the one five-edit wheel, holding the original hub constraints."""

from __future__ import annotations

import gzip
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile import loaded_edit as q
from atompile.fetch import digest

from . import flexible_finals as original

d, pair, scan, t = original.d, original.pair, original.scan, original.t
encode, execute, STAGES = original.encode, original.execute, original.STAGES
ROOT = Path("runs/loaded-edit")


def reference(pins, library=None):
    """Reconstruct Flexible Finals and take the two controls by their oriented names."""
    pin = pins[str(q.old.PLAN)]
    doc, old = original.locked(pin, library)
    if doc["roles"]["league"] != q.SIX or q.FIVE in doc["drawings"]:
        raise ValueError("Earlier wheel identities changed")
    prior = q.d.read(q.old.REPORT, pins[str(q.old.REPORT)], q.old.LIMIT)
    rows = t.read(q.old.RAW)
    rebuilt = original.report(doc, pin, rows, old, pins[str(q.old.RAW)])
    if encode(prior) != encode(rebuilt):
        raise ValueError("Could not reproduce original grades")
    table, _ = q.old.observations(doc, rows, old, t.settings())
    controls = {w: table[w] for w in q.CONTROLS.values()}
    if any(q.old.coverage(controls[k])["usable"] != n for k, n in [(q.SIX, 29), (q.UNIFORM, 32)]):
        raise ValueError("Different control coverage")
    return controls, doc


def drawing_set(pins, prior):
    motion = q.d.read(q.drive.PLAN, pins[str(q.drive.PLAN)])
    if motion["protocol"] != q.drive.PIN or set(motion["drawings"]) != set(q.drive.WORDS):
        raise ValueError("Five Edits nominations changed")
    drawings = {w: original.geometry(w)[1] for w in q.drive.WORDS}
    for w, v in drawings.items():
        q.geometry(w, v, motion["drawings"][w])
        if w != q.FIVE and v != prior["drawings"][w]:
            raise ValueError("Different reference wheel")
    return drawings


def start(case):
    return case["drawing"], case["index"], case["sign"]


def check_seats(prior, rigid):
    required = {start(v): v["rigid"] for v in prior["cases"] if v["drawing"] in q.CONTROLS.values()}
    cohort = set(required) | {start(v) for v in q.grid()}
    if (
        len(required) != 128
        or len(cohort) != 192
        or set(rigid) != cohort
        or any(encode(v) != encode(rigid[k]) for k, v in required.items())
    ):
        raise ValueError("A reference seat changed or is missing")
    return [dict(**case, rigid=rigid[start(case)], source_key=None) for case in q.grid()]


def setup(pin):
    return dict(
        plan=pin,
        protocol=q.PIN,
        runner=digest(Path(__file__)),
        reader=digest(Path(q.__file__)),
        fixture=original.stamp(),
        setup=d.read(pair.PILOT)["source"],
    )


def plan(*, reverse=False):
    pins = q.settings()["sources"]
    controls, prior = reference(pins)
    drawings = drawing_set(pins, prior)
    rigid = original.seats(q.drive.WORDS, reverse)
    cases = check_seats(prior, rigid)
    return dict(
        version=q.VERSION,
        protocol=q.PIN,
        sources=pins,
        environment=setup(None),
        controls={w: q.old.coverage(v) for w, v in controls.items()},
        drawings=drawings,
        cases=cases,
    )


def register(args):
    repeat = args.stage == "review"
    if q.PLAN.is_symlink() or q.PLAN.exists() != repeat:
        raise ValueError("Use an empty path or confirm the existing seats")
    doc = plan(reverse=repeat)
    d.f.budget(q.PLAN.parent, args.output_reserve_gb, 2_000_000)
    scan.write_once(q.PLAN, encode(doc), repeat)
    print(q.PLAN, digest(q.PLAN), len(doc["cases"]), q.d.stamp(doc["drawings"]), flush=True)


def locked(pin, library=None):
    doc = q.d.read(q.PLAN, pin, q.LIMIT)
    pins = q.settings()["sources"]
    controls, prior = reference(pins, library)
    if (
        doc["version"] != q.VERSION
        or doc["protocol"] != q.PIN
        or doc["sources"] != pins
        or doc["environment"] != setup(None)
        or doc["drawings"] != drawing_set(pins, prior)
        or doc["controls"] != {w: q.old.coverage(v) for w, v in controls.items()}
    ):
        raise ValueError("Loaded-edit experiment changed")
    for case, key in zip(doc["cases"], q.grid(), strict=True):
        if encode({k: case[k] for k in key}) != encode(key) or case["source_key"] is not None:
            raise ValueError("Different new pose")
        scan.checked([case["rigid"][k] for k in scan.FIELDS])
    return doc, controls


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


def report(doc, pin, new, controls, archive):
    measured = t.checked(new, doc)
    rows = q.classify(doc["cases"], new, t.settings())
    verdict = q.grade(controls, rows)
    finished = [r for r in new if r["record"]["stop"] is None]
    if len(finished) != measured["states"]:
        raise ValueError("Different number of measured endpoints")
    return dict(
        version=q.VERSION,
        inputs=setup(pin),
        archive=archive,
        payload=q.d.stamp(new),
        measured=measured,
        repeated=len(new),
        audited=len(finished),
        rechecked=len(finished),
        reused=sum(len(v) for v in controls.values()),
        max_difference_pN_nm=max((r["check"]["error_pN_nm"] for r in finished), default=None),
        returned_evaluations=sum(r["record"]["solver"]["evaluations"] for r in finished),
        results=verdict,
    )


def collect(args):
    write = args.stage == "pack"
    if args.stage not in ("pack", "verify", "check"):
        raise ValueError("Wrong archive mode")
    doc, old = locked(args.plan, args.library if args.stage != "check" else None)
    if write and any(p.exists() or p.is_symlink() for p in (q.REPORT, q.RAW)):
        raise ValueError("Use fresh output paths")
    if args.stage == "check":
        if encode(doc) != encode(plan(reverse=True)):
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
    print(data["measured"], data["results"]["primary"], data["results"]["secondary"])
    print(q.REPORT, digest(q.REPORT), digest(q.RAW))
    return data
