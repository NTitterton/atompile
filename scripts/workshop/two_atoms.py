"""Run two orders of Two Atoms, commit the shared shortlist and check either archive."""

from __future__ import annotations

import argparse
import gzip
import io
import time
from pathlib import Path

from atompile import two_atoms as s
from atompile.fetch import digest
from nanollm.workshop import two_atoms as lab

if __package__:
    from . import evolving_paths as io_ops
    from .split_paths import step
else:
    import evolving_paths as io_ops
    from split_paths import step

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
        raise ValueError("Repair menu reversal disagrees")
    panels = list(book["panels"].values())
    print(pin, sum(x["count"] for x in panels), sum(len(x["accepted"]) for x in panels))


def tag(mode, pin, k):
    return dict(
        version="two-atoms-batch-1",
        protocol=s.PIN,
        menus=pin,
        order=mode,
        start=s.START,
        method=k,
        depth=0,
    )


def collect(args, panels, *, repeat=True):
    receipts = {}
    for mode in MODES if repeat else MODES[:1]:
        expected = set()
        for k in panels:
            info = tag(mode, args.menus, k)
            expected.add(io_ops.location(args.root, info))
            data = step(args, info)
            if s.encode(receipts.setdefault(k, data)) != s.encode(data):
                raise ValueError("Repeated search differs")
        if expected != set((args.root / mode).glob("*.json")):
            raise ValueError("Missing or unplanned search batch")
    return receipts


def sweep(args, book, stock, roots):
    reverse = args.mode == "repeat"
    if not reverse and (args.root / "repeat").exists():
        raise ValueError("Already began repeat")
    panels = book["panels"]
    if reverse:
        s.review(args.menus, book, stock, roots, collect(args, panels, repeat=False))
    start = time.monotonic()
    for k in s.GROUPS[::-1] if reverse else s.GROUPS:
        info = tag(args.mode, args.menus, k)
        if io_ops.location(args.root, info).exists():
            rows = step(args, info)
        else:
            rows = lab.measure(stock, roots[s.START], k, panels[k], reverse)
            step(args, info, rows)
        s.evaluate_panel(stock, roots[s.START], k, panels[k], rows)
        if reverse and s.encode(step(args, tag("measure", args.menus, k))) != s.encode(rows):
            raise ValueError("Second traversal differs")
        print(args.mode, k, len(rows), round(time.monotonic() - start, 2), "s", flush=True)
    s.review(args.menus, book, stock, roots, collect(args, panels, repeat=reverse))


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
    ap.add_argument("--root", type=Path, default=Path("runs/two-atoms"))
    ap.add_argument("--reserve-gb", type=float, default=10)
    args = ap.parse_args(argv)
    if args.mode in ("menus", "confirm"):
        setup(args)
        return
    book, stock, roots = s.prepared(args.menus)
    if book["source"] != lab.source():
        raise ValueError("Different Two Atoms solver")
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
