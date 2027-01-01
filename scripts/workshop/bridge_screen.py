"""Rebuild all spring responses twice before publishing a fixed force ballot."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from atompile import bridge_screen as score
from atompile.fetch import digest

if __package__:
    from . import restored_paths as files
else:
    import restored_paths as files

b = score.b
SINGLE = 96_000
MODES = ("measure", "repeat")


def batches(items):
    return [items[i : i + score.BLOCK] for i in range(0, len(items), score.BLOCK)]


def extract(path, i, version, items, f):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.parent.is_symlink()
        or path.stat().st_size > SINGLE
    ):
        raise ValueError("Missing or oversized screen block")
    payload = json.loads(path.read_bytes())
    rows = payload["rows"]
    if b.encode(dict(chunk=i, study=version, rows=rows, sha256=b.stamp(rows))) != path.read_bytes():
        raise ValueError("Unknown bridge screen")
    for item, row in zip(items, rows, strict=True):
        if b.encode(row) != b.encode(score.record(f, item, row["k_A2"])):
            raise ValueError("Invalid spring score")
    return rows


def location(root, mode, i):
    return root / mode / f"part-{i:03d}.json"


def ensure_closed(root, mode, n):
    folder = root / mode
    paths = {location(root, mode, i) for i in range(n)}
    if root.is_symlink() or folder.is_symlink() or set(folder.iterdir()) != paths:
        raise ValueError("Missing or unexpected inventory files")


def compute(root, mode, f, items, version, reserve):
    from nanollm.workshop import bridge_measure as study

    reverse = mode == "repeat"
    parts = batches(items)
    folder = root / mode
    if mode not in MODES or root.is_symlink() or folder.is_symlink():
        raise ValueError("Unexpected root or mode")
    if reverse:
        ensure_closed(root, "measure", len(parts))
    elif (root / "repeat").exists() or (root / "repeat").is_symlink():
        raise ValueError("Repeat already started")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    step = -1 if reverse else 1
    done = 0
    for i in range(len(parts))[::step]:
        path = location(root, mode, i)
        if not path.exists():
            files.budget(folder, reserve, 2 * SINGLE)
            rows = [study.solve(f, action, reverse) for action in parts[i][::step]][::step]
            payload = dict(chunk=i, study=version, rows=rows, sha256=b.stamp(rows))
            files.save(path, b.encode(payload), SINGLE)
        current = extract(path, i, version, parts[i], f)
        if reverse:
            ref = location(root, "measure", i)
            if b.encode(current) != b.encode(extract(ref, i, version, parts[i], f)):
                raise ValueError("Inventory differs on reversed traversal")
        done += len(current)
        print(mode, done, "of", len(items), "block", i, flush=True)
    ensure_closed(root, mode, len(parts))


def collect(root, f, items, version):
    parts = batches(items)
    for mode in MODES:
        ensure_closed(root, mode, len(parts))
    out = []
    for i, part in enumerate(parts):
        first, second = [extract(location(root, m, i), i, version, part, f) for m in MODES]
        if b.encode(first) != b.encode(second):
            raise ValueError("Different spring records")
        out.extend(first)
    return out


def bind(pin):
    from nanollm.workshop import bridge_measure

    return b.stamp(
        dict(
            protocol=score.p.PIN,
            choices=pin,
            script=digest(Path(__file__)),
            solver=digest(Path(bridge_measure.__file__)),
            grade=score.source(),
        )
    )


def record(pin, root, data, f, jobs, version, verify, reserve):
    if any(q.is_symlink() or q.exists() != verify for q in (score.REPORT, score.RAW)):
        raise ValueError("Record fresh files or verify both")
    rows = collect(root, f, jobs, version)
    body = b.encode(rows)
    if len(body) > score.LIMIT:
        raise ValueError("Large bridge assessment")
    if not verify:
        files.budget(score.REPORT.parent, reserve, 2 * score.LIMIT)
        files.save(score.RAW, gzip.compress(body, compresslevel=4, mtime=0), score.LIMIT)
    raw = digest(score.RAW)
    if b.encode(b.read(score.RAW, raw, score.LIMIT, archive=True)) != body:
        raise ValueError("Changed screen results")
    result = score.grade(pin, data, f, jobs, rows, raw)
    if not verify:
        files.save(score.REPORT, b.encode(result), score.LIMIT)
    if score.REPORT.stat().st_size > score.LIMIT or score.REPORT.read_bytes() != b.encode(result):
        raise ValueError("Changed screen or ballot")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inputs", *MODES, "record", "verify", "check"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--picks")
    parser.add_argument("--sha256")
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.phase == "check":
        if not args.sha256:
            parser.error("Specify the screen digest")
        result, _ = score.locked(args.sha256)
    else:
        if not args.picks or args.root is None:
            parser.error("Specify public --picks and separate --root")
        data, f, jobs = score.inputs(args.picks)
        version = bind(args.picks)
        if args.phase == "inputs":
            print(version, len(jobs), len(batches(jobs)))
            return
        if args.phase in MODES:
            compute(args.root, args.phase, f, jobs, version, args.reserve_gb)
            return
        result = record(
            args.picks,
            args.root,
            data,
            f,
            jobs,
            version,
            args.phase == "verify",
            args.output_reserve_gb,
        )
    print(
        digest(score.REPORT),
        result["total"],
        result["unresolved"],
        len(result["force_jobs"]),
        result["primary"],
    )


if __name__ == "__main__":
    main()
