"""Repeat the single- and two-path spring library, independently of the design ballots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import two_bridges as rule
from atompile.fetch import digest

if __package__:
    from . import restored_paths as files
else:
    import restored_paths as files

SINGLE = files.SINGLE
MODES = files.MODES
budget, save, location = files.budget, files.save, files.location
ensure_closed = files.ensure_closed


def inputs():
    from nanollm.workshop import two_bridges as study

    f = study.bank()[0]
    items = rule.experiments(f)
    return items, rule.stamp([rule.PIN, items, rule.sources()])


def extract(path, i, version, items):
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
        rule.validate(row, action)
    return data


def batches(items):
    return [items[i : i + 64] for i in range(0, len(items), 64)]


def compute(root, mode, items, version, reserve):
    from nanollm.workshop import two_bridges as study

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
            rows = [study.measure(action, reverse=reverse) for action in parts[i][::step]][::step]
            payload = dict(chunk=i, study=version, rows=rows, sha256=rule.stamp(rows))
            save(path, rule.encode(payload), SINGLE)
        current = extract(path, i, version, parts[i])
        if reverse:
            ref = location(root, "measure", i)
            if rule.encode(current) != rule.encode(extract(ref, i, version, parts[i])):
                raise ValueError("Inventory differs on reversed traversal")
        done += len(current)
        print(mode, done, "of", len(items), "block", i, flush=True)
    ensure_closed(root, mode, len(parts))


def collect(root, items, version):
    parts = batches(items)
    for mode in MODES:
        ensure_closed(root, mode, len(parts))
    out = []
    for i, part in enumerate(parts):
        first, second = [extract(location(root, m, i), i, version, part) for m in MODES]
        if rule.encode(first) != rule.encode(second):
            raise ValueError("Different spring records")
        out.extend(first)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", *MODES, "record", "verify", "check"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    parser.add_argument("--sha256")
    args = parser.parse_args(argv)
    if args.mode == "check":
        if not args.sha256:
            parser.error("Expected --sha256")
        doc = rule.locked(args.sha256)
        print(args.sha256, doc["geometry"], doc["unresolved"])
        return
    items, version = inputs()
    if args.mode == "inputs":
        print(version, len(items))
        return
    if args.root is None:
        parser.error("Expected --root")
    if args.mode in MODES:
        compute(args.root, args.mode, items, version, args.reserve_gb)
        return
    from nanollm.workshop import two_bridges as study

    rows = collect(args.root, items, version)
    doc = rule.report(study.bank()[0], rows)
    body = rule.encode(doc)
    out = rule.INTERACTIONS
    if args.mode == "record":
        budget(out.parent, args.output_reserve_gb, 2 * rule.LIMIT)
        save(out, body, rule.LIMIT)
    if out.is_symlink() or out.stat().st_size > rule.LIMIT or out.read_bytes() != body:
        raise ValueError("Changed interaction records")
    print(digest(out), doc["geometry"], doc["unresolved"], doc["missing_terms"])


if __name__ == "__main__":
    main()
