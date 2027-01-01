"""Freeze legal first exchanges. Run two orders, save the public ledger and replay it."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import io
import json
import math
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from atompile import evolving_paths as study
from atompile.fetch import atomic_json, digest
from nanollm.workshop import evolving_paths as engine

MODES = ("measure", "repeat")
RESUME_LIMIT = 400_000


def budget(folder, reserve, size):
    if (
        not math.isfinite(reserve)
        or reserve < 1
        or shutil.disk_usage(folder).free < reserve * 1e9 + size
    ):
        raise ValueError("Insufficient storage reserve")


@contextmanager
def lock(root, *, verify=False):
    if root.is_symlink():
        raise ValueError("Use a local work directory")
    if not verify:
        root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir() or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Wrong work folder")
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if verify else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def write(path, body, limit, reserve):
    if path.is_symlink() or len(body) > limit:
        raise ValueError("Unsafe report")
    budget(path.parent, reserve, len(body))
    with path.open("xb") as f:
        f.write(body)


def rollout_id(mode, pin, book, root, arm, depth):
    return dict(
        version="evolving-step-1",
        protocol=study.PIN,
        reader=study.stamp(book["reader"]),
        runner=digest(Path(__file__)),
        starts=pin,
        start=root,
        method=arm,
        order=mode,
        depth=depth,
    )


def location(root, tag):
    return root / tag["order"] / f"{tag['start']}-{tag['method']}-{tag['depth']:02}.json"


def read(root, tag, *, require=True):
    path = location(root, tag)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Linked trajectory")
    if not require and not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > RESUME_LIMIT:
        raise ValueError("Missing or oversized generation")
    data = json.loads(path.read_bytes())
    if data["id"] != tag or data["hash"] != study.stamp(data["value"]):
        raise ValueError("Changed run record")
    return data["value"]


def write_step(root, tag, block, reserve):
    budget(root, reserve, RESUME_LIMIT)
    path = location(root, tag)
    if path.is_symlink() or path.exists():
        raise ValueError("Refuse to replace a generation")
    atomic_json(path, dict(id=tag, hash=study.stamp(block), value=block))
    if study.encode(read(root, tag)) != study.encode(block):
        raise ValueError("Private record changed")


def input_book(pin):
    book = study.registered(pin)
    if book["reader"] != engine.source():
        raise ValueError("Different solver or rules")
    return book


def sweep(args):
    stock = study.stock()
    book = input_book(args.starts)
    reverse = args.mode == "repeat"
    order = [(k, a) for k in study.STARTS for a in study.ARMS]
    if reverse:
        order.reverse()
    t = time.monotonic()
    with lock(args.root):
        if reverse:
            collect(args, book, repeat=False)
        elif (args.root / "repeat").exists():
            raise ValueError("Repeat already started")
        for k, arm in order:
            run_one(args, book, stock, k, arm, reverse, t)


def run_one(args, book, stock, k, arm, reverse, start):
    def tag(depth, mode=args.mode):
        return rollout_id(mode, args.starts, book, k, arm, depth)

    def compare(depth, value):
        if reverse and study.encode(read(args.root, tag(depth, "measure"))) != study.encode(value):
            raise ValueError("The repeated chain search changed")
        print(
            args.mode,
            k,
            arm,
            depth,
            "of",
            study.ROUNDS,
            len(value["children"]),
            "trials",
            round(time.monotonic() - start, 2),
            "seconds",
            flush=True,
        )

    engine.evolve(
        stock,
        book,
        k,
        arm,
        reverse,
        lambda d: read(args.root, tag(d), require=False),
        lambda d, b: write_step(args.root, tag(d), b, args.reserve_gb),
        compare,
    )


def collect(args, book, *, repeat=True):
    data = {k: {a: [] for a in study.ARMS} for k in study.STARTS}
    for mode in MODES if repeat else MODES[:1]:
        expected = set()
        reverse = mode == "repeat"
        for k in study.STARTS:
            for a in study.ARMS:
                steps = data[k][a]
                for depth in range(1, study.ROUNDS + 1):
                    tag = rollout_id(mode, args.starts, book, k, a, depth)
                    value = read(args.root, tag)
                    expected.add(location(args.root, tag))
                    if reverse:
                        if depth > len(steps) or study.encode(value) != study.encode(
                            steps[depth - 1]
                        ):
                            raise ValueError("Different populations in second search")
                    else:
                        steps.append(value)
                    if not study.best(value["children"]):
                        break
        if set((args.root / mode).glob("*.json")) != expected:
            raise ValueError("Unexpected generations")
    study.review(args.starts, book, data)
    return data


def pack(args):
    book = input_book(args.starts)
    if args.mode == "check":
        doc, choices = study.locked(args.search)
        if doc["roots"] != args.starts or len(choices) != doc["finalists"]:
            raise ValueError("Different finalist pool")
    else:
        create = args.mode == "record"
        if any(p.is_symlink() or p.exists() == create for p in (study.SEARCH, study.RAW)):
            raise ValueError("Record only new reports or verify existing ones")
        with lock(args.root, verify=True):
            data = collect(args, book)
        report, choices = study.review(args.starts, book, data)
        raw = study.encode(data)
        if len(raw) > study.LIMIT:
            raise ValueError("Oversized search ledger")
        if create:
            stream = io.BytesIO()
            with gzip.GzipFile(mode="wb", fileobj=stream, mtime=0, compresslevel=6) as f:
                f.write(raw)
            write(study.RAW, stream.getvalue(), study.LIMIT, args.reserve_gb)
        doc = dict(report, archive=digest(study.RAW))
        body = study.encode(doc)
        if create:
            write(study.SEARCH, body, study.SIZE, args.reserve_gb)
        verified, rebuilt = study.locked(digest(study.SEARCH))
        if (
            study.encode(verified) != body
            or rebuilt != choices
            or study.encode(study.read(study.RAW, doc["archive"], study.LIMIT, True)) != raw
        ):
            raise ValueError("Published search differs from work files")
    print("ledger", digest(study.SEARCH), digest(study.RAW), doc["trials"], doc["finalists"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("roots", "confirm", *MODES, "record", "verify", "check"))
    parser.add_argument("--root", type=Path, default=Path("runs/evolving-paths"))
    parser.add_argument("--starts")
    parser.add_argument("--search")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    if bool(args.starts) != (args.mode != "roots") or bool(args.search) != (args.mode == "check"):
        parser.error("Supply --starts after roots and --search only with check")
    if args.mode in ("roots", "confirm"):
        book = engine.initial(study.stock())
        body = study.encode(book)
        if args.mode == "roots":
            write(study.ROOTS, body, study.SIZE, args.reserve_gb)
        initial = input_book(args.starts or digest(study.ROOTS))
        if body != study.ROOTS.read_bytes() or initial != book:
            raise ValueError("Changed initial proposals")
        print(
            "initial", digest(study.ROOTS), [x["census"]["tried"] for x in book["roots"].values()]
        )
    elif args.mode in MODES:
        sweep(args)
    else:
        pack(args)


if __name__ == "__main__":
    main()
