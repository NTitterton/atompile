"""Rebuild the full restored path inventory twice without opening force results."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from atompile import restored_paths as rule
from atompile.fetch import digest

SINGLE = 96_000
MODES = ("measure", "repeat")
FEATURES = "4fc419594e607c0be7b8f9a5250182ea99a03b61cf5336b9871bd5a1c14e97c4"
ORDER = "c4208822e7da49eb2fa9b3c6ad7dc4dac1bfcea9ac0bae1f0d6368df0f6e6f39"


def inputs():
    from nanollm.workshop import restored_paths as study

    f = study.inputs()[0]
    actions = rule.enumerate_moves(f)
    if rule.stamp(f) != FEATURES or rule.stamp(actions) != ORDER:
        raise ValueError("Different features or inventory")
    return f, actions, rule.stamp([rule.PIN, FEATURES, ORDER, rule.signature()])


def budget(folder, reserve, extra):
    if (
        not math.isfinite(reserve)
        or reserve < 1
        or folder.is_symlink()
        or shutil.disk_usage(folder).free < reserve * 1e9 + extra
    ):
        raise ValueError("Insufficient reserve")


def save(path, raw, limit):
    if len(raw) > limit or path.is_symlink() or path.exists() or path.parent.is_symlink():
        raise ValueError("Use a new bounded record")
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(raw)
        temp.flush()
        os.link(temp.name, path)


def extract(path, i, version, items, f):
    if (
        path.is_symlink()
        or path.parent.is_symlink()
        or not path.is_file()
        or path.stat().st_size > SINGLE
    ):
        raise ValueError("Missing or oversized block")
    body = path.read_bytes()
    doc = json.loads(body)
    data = doc["rows"]
    payload = dict(chunk=i, study=version, rows=data, sha256=rule.stamp(data))
    if rule.encode(payload) != body:
        raise ValueError("Changed block")
    for row, action in zip(data, items, strict=True):
        rule.inspect(row, action, f)
    return data


def batches(items):
    return [items[i : i + rule.BLOCK] for i in range(0, len(items), rule.BLOCK)]


def location(root, mode, i):
    return root / mode / f"part-{i:03d}.json"


def ensure_closed(root, mode, n):
    folder = root / mode
    paths = {location(root, mode, i) for i in range(n)}
    if root.is_symlink() or folder.is_symlink() or set(folder.iterdir()) != paths:
        raise ValueError("Missing or unexpected inventory files")


def compute(root, mode, f, items, version, reserve):
    from nanollm.workshop import restored_paths as study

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
            budget(folder, reserve, 2 * SINGLE)
            rows = [study.check(action) for action in parts[i][::step]][::step]
            payload = dict(chunk=i, study=version, rows=rows, sha256=rule.stamp(rows))
            save(path, rule.encode(payload), SINGLE)
        current = extract(path, i, version, parts[i], f)
        if reverse:
            ref = location(root, "measure", i)
            if rule.encode(current) != rule.encode(extract(ref, i, version, parts[i], f)):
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
        if rule.encode(first) != rule.encode(second):
            raise ValueError("Different spring records")
        out.extend(first)
    return out


def record(f, rows, create, reserve):
    data = rule.encode(rows)
    if len(data) > rule.BOUNDS[1]:
        raise ValueError("Oversized restoration inventory")
    rule.summary(f, rows)
    if create:
        budget(rule.RAW.parent, reserve, sum(rule.BOUNDS))
        if rule.LIST.is_symlink() or rule.LIST.exists():
            raise ValueError("Report already exists")
        save(rule.RAW, gzip.compress(data, compresslevel=5, mtime=0), rule.BOUNDS[1])
        doc = rule.report(f, rows, digest(rule.RAW))
        save(rule.LIST, rule.encode(doc), rule.BOUNDS[0])
    check(f, rows, digest(rule.LIST))


def check(f, rows, pin):
    stored, records = rule.locked(pin)
    if (
        rule.encode(f) != rule.encode(stored)
        or rows is not None
        and rule.encode(rows) != rule.encode(records)
    ):
        raise ValueError("Different restored path archive")
    print(pin, digest(rule.RAW))
    print(rule.summary(stored, records))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inputs", *MODES, "record", "verify", "check"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    if args.phase not in ("inputs", "check") and args.root is None:
        parser.error("Supply --root for the two original scans")
    if args.phase == "check" and not args.sha256:
        parser.error("Check the --sha256 from the published inventory")
    if args.phase == "check":
        f, rows = rule.locked(args.sha256)
        if rule.stamp(f) != FEATURES or rule.stamp(rule.enumerate_moves(f)) != ORDER:
            raise ValueError("Unexpected inventory")
        print(args.sha256, rule.summary(f, rows))
        return
    f, items, version = inputs()
    if args.phase == "inputs":
        print(version, len(items), len(f["labels"]))
    elif args.phase in MODES:
        compute(args.root, args.phase, f, items, version, args.reserve_gb)
    else:
        record(
            f, collect(args.root, f, items, version), args.phase == "record", args.output_reserve_gb
        )


if __name__ == "__main__":
    main()
