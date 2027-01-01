"""Run two orders of Split Paths, commit the shared shortlist and check either archive."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import time
from pathlib import Path

from atompile import split_paths as s
from atompile.fetch import atomic_json, digest
from nanollm.workshop import split_paths as lab

if __package__:
    from . import evolving_paths as io_ops
else:
    import evolving_paths as io_ops

MODES = ("measure", "repeat")


def setup(args):
    create = args.mode == "menus"
    if s.MENU.is_symlink() or s.MENU.exists() == create:
        raise ValueError("Write an unused menu or confirm an existing one")
    book = lab.prepare(not create)
    raw = s.encode(book)
    if create:
        io_ops.write(s.MENU, raw, s.SIZE, args.reserve_gb)
    pin = digest(s.MENU)
    if not create and pin != args.menus:
        raise ValueError("Different public menu digest")
    verified, _, _ = s.prepared(pin)
    if s.encode(verified) != raw or raw != s.MENU.read_bytes():
        raise ValueError("Split menu reversal disagrees")
    panels = list(book["panels"].values())
    print(pin, sum(x["count"] for x in panels), sum(len(x["accepted"]) for x in panels))


def tag(mode, pin, name, loss, depth):
    return dict(
        version="split-round-1",
        protocol=s.PIN,
        menus=pin,
        order=mode,
        start=name,
        method=f"loss-{loss}",
        depth=depth,
    )


def step(args, info, value=None):
    path = io_ops.location(args.root, info)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Linked working files")
    if value is not None:
        io_ops.budget(args.root, args.reserve_gb, s.SIZE)
        if path.exists():
            raise ValueError("Expected unused round file")
        atomic_json(path, dict(id=info, hash=s.stamp(value), value=value))
    if not path.is_file() or path.stat().st_size > s.SIZE:
        raise ValueError("Wrong saved round")
    stored = json.loads(path.read_bytes())
    recovered = stored["value"]
    if (
        stored["id"] != info
        or stored["hash"] != s.stamp(recovered)
        or (value is not None and s.encode(value) != s.encode(recovered))
    ):
        raise ValueError("Damaged or reassigned round")
    return recovered


def collect(args, panels, *, repeat=True):
    all_data = {k: [] for k in panels}
    for mode in MODES if repeat else MODES[:1]:
        expected = set()
        for name, n in s.groups():
            stages = all_data[s.key(name, n)]
            for depth in range(s.DEPTH + 1):
                info = tag(mode, args.menus, name, n, depth)
                expected.add(io_ops.location(args.root, info))
                value = step(args, info)
                if mode == "measure":
                    stages.append(value)
                elif depth >= len(stages) or s.encode(stages[depth]) != s.encode(value):
                    raise ValueError("Different repeated search")
                if not s.best(value["rows"], "parent", 1):
                    break
        if expected != set((args.root / mode).glob("*.json")):
            raise ValueError("Extra or missing rounds")
    return all_data


def sweep(args, book, stock, roots):
    reverse = args.mode == "repeat"
    start = time.monotonic()
    if not reverse and (args.root / "repeat").exists():
        raise ValueError("Repeat has already started")
    if reverse:
        s.review(args.menus, book, stock, roots, collect(args, book["panels"], repeat=False))
    todo = s.groups()
    for name, n in reversed(todo) if reverse else todo:
        root = roots[name]
        origin = root["root"]
        lookup = {origin["carbon_sha256"]: frozenset(origin["removed"])}
        prior = []
        panel = book["panels"][s.key(name, n)]
        for depth in range(s.DEPTH + 1):
            info = tag(args.mode, args.menus, name, n, depth)
            path = io_ops.location(args.root, info)
            if path.exists():
                value = step(args, info)
            else:
                value = lab.measure(stock, root, n, lookup, prior, panel, depth, reverse)
                step(args, info, value)
            if reverse:
                original = step(args, tag("measure", args.menus, name, n, depth))
                if s.encode(original) != s.encode(value):
                    raise ValueError("Repeated generation disagrees")
            s.check_stage(stock, root, n, panel, lookup, prior, value, depth)
            prior = value["rows"]
            print(
                args.mode,
                name,
                n,
                depth,
                len(prior),
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
            if not s.best(prior, "parent", 1):
                break
    s.review(args.menus, book, stock, roots, collect(args, book["panels"], repeat=reverse))


def save(args, book, stock, roots):
    create = args.mode == "record"
    if any(path.is_symlink() or path.exists() == create for path in (s.SEARCH, s.RAW)):
        raise ValueError("Refuse to replace or mix search ledgers")
    data = collect(args, book["panels"])
    summary = s.review(args.menus, book, stock, roots, data)
    raw = s.encode(data)
    if len(raw) > s.LIMIT:
        raise ValueError("Oversized ledger")
    if create:
        stream = io.BytesIO()
        with gzip.GzipFile(mode="wb", fileobj=stream, mtime=0, compresslevel=6) as out:
            out.write(raw)
        io_ops.write(s.RAW, stream.getvalue(), s.LIMIT, args.reserve_gb)
    doc = dict(summary, archive=digest(s.RAW))
    if create:
        io_ops.write(s.SEARCH, s.encode(doc), s.SIZE, args.reserve_gb)
    if (
        s.encode(s.locked(digest(s.SEARCH))) != s.encode(doc)
        or s.encode(s.read(s.RAW, doc["archive"], s.LIMIT, True)) != raw
    ):
        raise ValueError("Archive and recorded measurements differ")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("menus", "confirm", *MODES, "record", "verify", "check"))
    ap.add_argument("--menus")
    ap.add_argument("--search")
    ap.add_argument("--root", type=Path, default=Path("runs/split-paths"))
    ap.add_argument("--reserve-gb", type=float, default=10)
    args = ap.parse_args(argv)
    if args.mode in ("menus", "confirm"):
        setup(args)
        return
    book, stock, roots = s.prepared(args.menus)
    if book["source"] != lab.source():
        raise ValueError("Different Split Paths solver")
    if args.mode == "check":
        doc = s.locked(args.search)
        if doc["menus"] != args.menus:
            raise ValueError("Different menu")
    else:
        with io_ops.lock(args.root, verify=args.mode not in MODES):
            if args.mode in MODES:
                sweep(args, book, stock, roots)
                return
            doc = save(args, book, stock, roots)
    print(digest(s.SEARCH), digest(s.RAW), doc["trials"], doc["unique"], len(doc["jobs"]))


if __name__ == "__main__":
    main()
