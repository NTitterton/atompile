"""Measure prepared contacts, then repeat the same clamped minimizations from a second state."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

from atompile import contact_preparation as grade
from atompile.fetch import digest
from nanollm.workshop import contact_preparation as job

if __package__:
    from . import contact_bending as earlier
else:
    import contact_bending as earlier


peaks = earlier.peaks
hold = grade.held
f, op, encode, store = peaks.f, peaks.op, peaks.encode, peaks.store
CONFIG = Path("configs/contact-preparation.json")
FROZEN = Path("reports/contact-preparation.json")
PREPARED = Path("reports/prepared-holds.json")
LIMIT = 6_000_000
WORK = None


def settings():
    cfg = op.cycles.s.validate(CONFIG, grade.PIN)
    grade.inputs(cfg)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["inputs"].items()):
        raise ValueError("Changed preparation sources")
    return cfg


def raw_path(path):
    return path.with_suffix(".json.gz")


def base(args):
    cfg = settings()
    refs = cfg["inputs"]
    db = hold.evidence(args.folder, sha256=cfg["dataset"])
    prev, meta = earlier.run_id(
        SimpleNamespace(measured=refs[str(peaks.REPORT)], manifest=cfg["dataset"]), db
    )
    bodies = hold.library(db)
    reference, points = earlier.references(bodies, prev, meta, "validate", None, None)
    if reference["issues"]:
        raise ValueError("Invalid isolated references")
    header = dict(
        version=cfg["version"],
        rules=grade.PIN,
        manifest=db.sha256,
        separated=digest(earlier.BASE),
        runner=digest(Path(__file__)),
        grade=digest(Path(grade.__file__)),
        solver=digest(Path(job.__file__)),
    )
    env = dict(
        cfg=cfg, rows=list(hold.contacts(db)), bodies=bodies, points=points, reference=reference
    )
    if args.phase == "holds":
        if not args.frozen or digest(FROZEN) != args.frozen:
            raise ValueError("Need the first report")
        env["initial"] = read_first(env, header)
        header = dict(**header, frozen=args.frozen)
    return db, env, header


def prepared(env, i, observed=None, engine=None, library=None):
    return job.initial(
        env["cfg"],
        env["rows"][i],
        env["bodies"],
        env["points"],
        env["reference"],
        engine,
        library,
        observed,
    )


def receipt(header, rows, path, report):
    return dict(
        **header,
        archive=digest(raw_path(path)),
        payload=grade.score.stamp(rows),
        passes=2,
        **report,
    )


def read_first(env, header):
    rows = store.read(raw_path(FROZEN), LIMIT)
    summary = grade.summarize(env["rows"], rows)
    op.write_once(FROZEN, encode(receipt(header, rows, FROZEN, summary)), True)
    return rows


def start(args, env, pin):
    global WORK
    engine = job.sim.configure(peaks.inputs()[0], args.library)
    WORK = args, env, pin, engine


def second(env, i):
    row = env["rows"][i]
    first = env["initial"][i]
    prepared(env, i, observed=first)
    frame, _ = job.setup(env["bodies"], env["points"], row)
    return row, first, frame


def check_single(env, i, last, block):
    row, first, frame = second(env, i)
    grade.endpoint(row, first, last)
    data = None
    if last and last["state"]:
        if block.is_symlink() or block.stat().st_size > peaks.STATE_LIMIT:
            raise ValueError("Invalid saved state")
        data = block.read_bytes()
    elif block.is_symlink() or block.exists():
        raise ValueError("Unexpected state for excluded pose")
    if last is not None:
        job.sim.recover(frame, last, data)
    return data


def read(args, env, pin, i, phase):
    path, block = peaks.paths(args.root, phase, i)
    doc = store.read(path, peaks.ROW_LIMIT)
    if doc != dict(phase=phase, study=pin, id=i, reading=doc["reading"]):
        raise ValueError("Changed measurement identity")
    result = doc["reading"]
    if args.phase == "frozen":
        prepared(env, i, observed=result)
        return result, None
    return result, check_single(env, i, result, block)


def visit(i):
    args, env, pin, engine = WORK
    path, block = peaks.paths(args.root, args.mode, i)
    again = args.mode == "repeat"
    previous = read(args, env, pin, i, "measure") if again else None
    if not path.exists():
        if args.phase == "frozen":
            result = prepared(env, i, engine=engine, library=args.library)
        else:
            _, first, frame = second(env, i)
            result = None
            if not first["flags"]:
                f.budget(args.root, args.reserve_gb, 6_000_000)
                result, data = job.minimize(engine, args.library, frame)
                if data is not None:
                    if len(data) > peaks.STATE_LIMIT:
                        raise ValueError("Oversized state")
                    op.write_once(block, data, again)
        if again and encode(previous[0]) != encode(result):
            raise ValueError("Different readings on repeat")
        store.save(path, dict(study=pin, id=i, phase=args.mode, reading=result), peaks.ROW_LIMIT)
    row, data = read(args, env, pin, i, args.mode)
    if again and (encode(previous[0]) != encode(row) or data != previous[1]):
        raise ValueError("Failed repeat")
    return row is not None and not row["flags"]


def schedule(phase):
    return grade.selection() if phase == "holds" else list(range(256))


def measure(args, env, pin):
    root = args.root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or args.mode == "measure" and (root / "repeat").exists():
        raise ValueError("Do not add trials after repeating")
    for k in ("states", args.mode):
        path = root / k
        path.mkdir(mode=0o700, exist_ok=True)
        if path.is_symlink():
            raise ValueError("Unexpected path")
    tasks = schedule(args.phase)
    if args.mode == "repeat":
        tasks.reverse()
    need = (
        sum(not peaks.paths(root, args.mode, i)[1].exists() for i in tasks)
        if args.phase == "holds"
        else 0
    )
    f.budget(root, args.reserve_gb, need * peaks.STATE_LIMIT + 25_000_000)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=start,
        initargs=(args, env, pin),
    ) as pool:
        total = 0
        for j, ok in enumerate(pool.map(visit, tasks), 1):
            total += int(ok)
            if j % (4 if args.phase == "holds" else 32) == 0:
                print(args.mode, j, "of", len(tasks), "valid", total, flush=True)


def previous_states(db, env):
    """Read only the measured endpoints required for the comparison."""
    lookup = set(grade.selection())
    stream = hold.rows(db, "states", "relaxed", batch_size=1)
    index = 0
    for row in env["rows"]:
        if row["relaxed_row"] is None:
            continue
        state = next(stream)
        if state["id"] != row["id"] or index != row["relaxed_row"]:
            raise ValueError("Different order of static endpoints")
        if row["id"] in lookup:
            yield row["id"], hold.restore(env["bodies"], row, "relaxed", state)
        index += 1
        if row["id"] >= max(lookup):
            break


def collect(args, db, env, pin):
    root = args.root
    if root.is_symlink() or set(p.name for p in root.iterdir()) != {"measure", "repeat", "states"}:
        raise ValueError("Need two complete passes")
    for d in root.iterdir():
        if d.is_symlink() or not d.is_dir():
            raise ValueError("Invalid measurement directory")
    order = schedule(args.phase)
    for stage in peaks.STAGES:
        if set((root / stage).iterdir()) != {peaks.paths(root, stage, i)[0] for i in order}:
            raise ValueError("Unexpected record set")
    states = set()
    old = dict(previous_states(db, env)) if args.phase == "holds" else {}
    records = []
    for i in order:
        pair = [read(args, env, pin, i, k) for k in peaks.STAGES]
        if encode(pair[0][0]) != encode(pair[1][0]) or pair[0][1] != pair[1][1]:
            raise ValueError("Measurement changed")
        answer, data = pair[0]
        if args.phase == "holds":
            if data is not None:
                states.add(peaks.paths(root, "measure", i)[1])
            row, first, frame = second(env, i)
            answer = job.comparison(row, first, answer, frame, data, old.get(i))
        records.append(answer)
    if set((root / "states").iterdir()) != states:
        raise ValueError("Wrong collection of endpoint files")
    return records


def archive(args, db, env, header, pin):
    first = args.phase == "frozen"
    out = FROZEN if first else PREPARED
    raw = raw_path(out)
    if args.mode == "check":
        rows = store.read(raw, LIMIT)
        if first:
            for i, row in enumerate(rows):
                prepared(env, i, observed=row)
    else:
        rows = collect(args, db, env, pin)
    summary = (
        grade.summarize(env["rows"], rows)
        if first
        else grade.compare(env["rows"], env["initial"], rows)
    )
    if args.mode == "record":
        f.budget(out.parent, args.output_reserve_gb, 2 * LIMIT)
        store.save(raw, rows, LIMIT)
    if encode(store.read(raw, LIMIT)) != encode(rows):
        raise ValueError("Mismatched archived measurements")
    op.write_once(out, encode(receipt(header, rows, out, summary)), args.mode != "record")
    print(
        args.phase,
        digest(out),
        summary["valid"],
        [(k, x["matched"]) for k, x in summary["groups"].items()],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("frozen", "holds"))
    p.add_argument("mode", choices=(*peaks.STAGES, "record", "verify", "check"))
    p.add_argument("--root", type=Path)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--library", type=Path, default=job.sim.engine.SHARED)
    p.add_argument("--frozen")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    if args.mode != "check" and args.root is None:
        p.error("Use a separate directory for each stage")
    path = FROZEN if args.phase == "frozen" else PREPARED
    if args.mode == "record" and any(f.is_symlink() or f.exists() for f in (path, raw_path(path))):
        p.error("Choose an unused report path")
    db, env, header = base(args)
    pin = grade.score.stamp(dict(**header, phase=args.phase))
    if args.mode in peaks.STAGES:
        measure(args, env, pin)
    else:
        archive(args, db, env, header, pin)


if __name__ == "__main__":
    main()
