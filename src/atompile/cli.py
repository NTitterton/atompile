"""Inspect the public input index and assemble AtomPile from immutable objects."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from atompile.version import __version__

from . import grade
from .catalog import Catalog
from .fetch import GB, Budget, atomic_json, fetch_all, gigabytes
from .resources import CARDS, SNAPSHOTS, SOURCES
from .workspace import AVAILABLE, SPLITS, TASKS, restore

ROOT = Path(".local/pile")
RAW = ROOT / "raw"
DATA = Path("artifacts/atompile")


def parser():
    p = argparse.ArgumentParser(prog="atompile", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--sources", type=Path, default=SOURCES, help="Override the bundled source lock")
    sub = p.add_subparsers(required=True, dest="command")
    from . import (
        comparison,
        distribution,
        guide,
        installations,
        mounting_check,
        rebuild_choices,
        shim_lookup,
        shim_results,
        tables,
    )

    comparison.configure(sub)
    distribution.configure(sub)
    shim_results.configure(sub)
    shim_lookup.configure(sub)
    mounting_check.configure(sub)
    rebuild_choices.configure(sub)
    installations.configure(sub)
    guide.configure(sub)
    tables.configure(
        sub.add_parser(
            "download", help="Download or verify tables from the public AtomPile datasets"
        )
    )
    view = sub.add_parser("inspect", help="List snapshot tables, check a schema or read rows")
    view.add_argument("snapshot", type=Path, help="Directory containing manifest.json")
    view.add_argument("config", nargs="?", help="One dataset configuration")
    view.add_argument("split", nargs="?", help="One split in that configuration")
    view.add_argument("--sha256", help="Expected SHA-256 of manifest.json")
    mode = view.add_mutually_exclusive_group()
    mode.add_argument("--schema", action="store_true", help="Read the first shard's Arrow schema")
    mode.add_argument("--files", action="store_true", help="List just the required table paths")
    view.add_argument("--take", type=int, help="Print up to N rows as JSON Lines, or limit --files")
    view.add_argument("--offset", type=int, default=0, help="Skip N rows in filename order")
    view.add_argument("--columns", nargs="+", help="Read selected top-level fields with --take")
    verify = sub.add_parser("verify", help="Hash an unpacked AtomPile dataset or nanoLLM adapter")
    verify.add_argument("snapshot", type=Path)
    verify.add_argument(
        "--also",
        action="append",
        type=Path,
        default=[],
        metavar="ROOT",
        help="Another directory of complete snapshots for --all. Repeat for more disks.",
    )
    verify.add_argument(
        "--all",
        action="store_true",
        help="Verify all twelve v1 snapshots or all items in the separate research index",
    )
    trust = verify.add_mutually_exclusive_group(required=True)
    trust.add_argument("--sha256", help="Expected SHA-256 of manifest.json")
    trust.add_argument("--index", type=Path, help="Trusted snapshot index from the project")
    trust.add_argument(
        "--v1",
        dest="index",
        action="store_const",
        const=SNAPSHOTS,
        help="Check against the v1 dataset and adapter index bundled with this reader",
    )
    question = sub.add_parser("question", help="Replay one science answer and export its geometry")
    question.add_argument("snapshot", type=Path)
    question.add_argument("dest", type=Path)
    question.add_argument("--split", choices=("train", "validation", "test"), default="train")
    question.add_argument("--sha256", help="Expected SHA-256 of the snapshot manifest")
    find = question.add_mutually_exclusive_group(required=True)
    find.add_argument("--row", type=int, help="Zero-based row within the split")
    find.add_argument("--id", help="Exact question ID from the same split")
    exam = sub.add_parser("exam", help="Prepare held-out questions and a separate answer key")
    exam.add_argument("snapshot", type=Path)
    exam.add_argument("dest", type=Path)
    exam.add_argument("--split", choices=("validation", "test"), default="validation")
    exam.add_argument("--sections", nargs="+", choices=grade.SECTIONS, default=grade.SECTIONS)
    exam.add_argument("--sha256", help="Expected SHA-256 of the snapshot manifest")
    grade.arguments(sub.add_parser("score", help="Score model answers on a prepared exam"))
    study = sub.add_parser(
        "workspace",
        help="Restore simulation tables and frozen prompts from a local dataset snapshot",
    )
    study.add_argument("snapshot", type=Path)
    study.add_argument("dest", type=Path)
    study.add_argument("--tasks", nargs="+", choices=AVAILABLE, default=TASKS)
    study.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    study.add_argument(
        "--fields", action="store_true", help="Also restore the large static contact fields"
    )
    study.add_argument("--sha256", help="Optional expected manifest digest")

    machines = sub.add_parser(
        "machines",
        help="Derive a portable machine training dataset from a complete local snapshot",
    )
    machines.add_argument("snapshot", type=Path)
    machines.add_argument("dest", type=Path)
    machines.add_argument("--sha256", help="Expected SHA-256 of the original manifest")
    machines.add_argument("--card", type=Path, default=CARDS / "machines.md")
    machines.add_argument("--report", type=Path)

    carbon = sub.add_parser(
        "carbon", help="Export elemental carbon and hydrocarbons with site-aligned forces"
    )
    carbon.add_argument("snapshot", type=Path)
    carbon.add_argument("dest", type=Path)
    carbon.add_argument("--sha256", help="Expected SHA-256 of the original manifest")
    carbon.add_argument("--card", type=Path, default=CARDS / "carbon.md")
    carbon.add_argument("--report", type=Path)
    carbon.add_argument("--reserve-gb", type=gigabytes, default=8 * GB)

    from .sft import SETS

    sft = sub.add_parser("sft", help="Write train-only conversational prompts and completions")
    sft.add_argument("snapshot", type=Path)
    sft.add_argument("dest", type=Path)
    sft.add_argument("--sha256", help="Expected SHA-256 of the original manifest")
    sft.add_argument("--families", nargs="+", choices=SETS, default=SETS)
    sft.add_argument("--card", type=Path, default=CARDS / "sft.md")
    sft.add_argument("--report", type=Path)

    mix = sub.add_parser("mix", help="Sample tasks and sources from AtomPile SFT into JSON Lines")
    mix.add_argument("snapshot", type=Path, help="Directory of the SFT edition")
    mix.add_argument("dest", type=Path)
    mix.add_argument(
        "--per-task", required=True, type=int, help="Maximum rows per task per configuration"
    )
    mix.add_argument("--seed", type=int, default=0)
    mix.add_argument("--sha256", help="Expected SHA-256 of the SFT manifest")

    drives = sub.add_parser(
        "drive-set", help="Create matched gear choices for both drive types from Two Drives"
    )
    drives.add_argument(
        "snapshot", type=Path, help="Folder with the Two Drives members and panels training tables"
    )
    drives.add_argument("dest", type=Path, help="New folder for the JSON Lines files")
    drives.add_argument(
        "--sha256", help="Manifest SHA-256 of a local build, defaults to the published edition"
    )
    drives.add_argument(
        "--min-gain",
        type=float,
        default=0.0,
        help="Require a score increase strictly above this margin",
    )

    sets = sub.add_parser(
        "repair-set",
        help="Build measured training examples from Rivals or Motor League",
    )
    sets.add_argument("snapshot", type=Path, help="Rivals folder, or Motor League with --torque")
    sets.add_argument("dest", type=Path)
    inputs = sets.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sha256", help="Use only Rivals with the given manifest SHA-256")
    inputs.add_argument(
        "--with-self-play",
        action="store_true",
        help="Combine the pinned Rivals release with sibling repairs and repair-episodes folders",
    )
    inputs.add_argument(
        "--torque",
        action="store_true",
        help="Use only the pinned Motor League training split under steady torque",
    )
    sets.add_argument(
        "--min-gain",
        type=float,
        default=0.0,
        help="Only export score differences strictly above this margin",
    )

    from .preferences import SETS as LEAGUES

    pref = sub.add_parser(
        "preferences", help="Pair the chosen and rejected programs from recorded self-play"
    )
    pref.add_argument("snapshot", type=Path)
    pref.add_argument("dest", type=Path)
    pref.add_argument("--sha256", help="Expected SHA-256 of the original manifest")
    pref.add_argument("--families", nargs="+", choices=LEAGUES, default=LEAGUES)
    pref.add_argument("--card", type=Path, default=CARDS / "preferences.md")
    pref.add_argument("--report", type=Path)

    from .rotors import SPLITS as PAIR_SPLITS
    from .rotors import TABLES

    pair = sub.add_parser(
        "pair", help="Recover two rotors, their bonds and contacts from a snapshot row"
    )
    pair.add_argument("snapshot", type=Path)
    pair.add_argument("dest", type=Path)
    pair.add_argument("--table", choices=TABLES, default="assembly_motion")
    pair.add_argument(
        "--split",
        choices=PAIR_SPLITS,
        help="Use train by default, test for assembly_edits or reducer tables, diagnostic for the large pair",
    )
    pair.add_argument(
        "--step", type=int, help="Actual saved integration step in long_drive or large_motor"
    )
    pair.add_argument("--row", type=int, default=0, help="Zero-based row in the named split")
    pair.add_argument(
        "--codes", nargs=5, help="Custom proposal for a prompt row, e.g. 000 100 204 303 400"
    )
    pair.add_argument(
        "--replay",
        action="store_true",
        help="Simulate the archived motion using the native integrator",
    )
    pair.add_argument("--sha256", help="Expected SHA-256 of the dataset manifest")

    reducer = sub.add_parser("reducer", help="Compare the measured 4:1 gear edits and failures")
    reducer.add_argument("snapshot", type=Path)
    reducer.add_argument("output", type=Path)
    reducer.add_argument("--sha256", help="Expected SHA-256 of the dataset manifest")

    drift = sub.add_parser(
        "drift", help="Compare the atomic motion inside four measured bearing sleeves"
    )
    drift.add_argument("snapshot", type=Path)
    drift.add_argument("output", type=Path)
    drift.add_argument("--sha256", help="Expected SHA-256 of the dataset manifest")

    turns = sub.add_parser(
        "turns", help="Compare time-matched motion under constant torque and fixed speed"
    )
    turns.add_argument("snapshot", type=Path)
    turns.add_argument("output", type=Path)
    turns.add_argument("--setup", type=int, help="Limit to one warm installation, numbered 0 to 63")
    turns.add_argument("--sha256", help="Expected SHA-256 of the snapshot manifest")

    atlas = sub.add_parser(
        "atlas", help="Browse a small set of verified structures from every source offline"
    )
    atlas.add_argument("snapshot", type=Path)
    atlas.add_argument("output", type=Path)
    atlas.add_argument("--split", choices=("train", "validation", "test", "all"), default="train")
    atlas.add_argument("--per-source", type=int, default=3)
    atlas.add_argument("--max-atoms", type=int, default=2048)
    atlas.add_argument(
        "--include-audit", action="store_true", help="Also display reserved diagnostic sources"
    )
    atlas.add_argument("--sha256", help="Expected SHA-256 of the snapshot manifest")

    subset = sub.add_parser("extract", help="Select frames by composition and available labels")
    subset.add_argument("snapshot", type=Path)
    subset.add_argument("dest", type=Path)
    subset.add_argument(
        "--split", choices=("train", "validation", "test", "audit"), default="train"
    )
    subset.add_argument("--source", help="Restrict to one upstream source ID")
    subset.add_argument("--composition", help="Reduced stoichiometry, e.g. C, SiC or C2H6")
    subset.add_argument("--geometry", help="One exact geometry SHA-256 from the index")
    subset.add_argument(
        "--require", nargs="+", choices=("energy", "forces", "stress", "charges"), default=[]
    )
    forces = subset.add_mutually_exclusive_group()
    forces.add_argument(
        "--ani-reference",
        action="store_true",
        help="Use aligned vectors from the authors' original archive for ANI-2x rows",
    )
    forces.add_argument(
        "--allow-suspect-forces",
        action="store_true",
        help="Also return raw ANI-2x rows for --require forces, for diagnostics only",
    )
    sampling = subset.add_mutually_exclusive_group()
    sampling.add_argument(
        "--limit", type=int, help="Total frames to return (default 8, maximum 10000)"
    )
    sampling.add_argument(
        "--per-source", type=int, help="Up to this many from each source (maximum 10000 total)"
    )
    subset.add_argument(
        "--seed", type=int, help="Sample from all matches instead of the first rows"
    )
    subset.add_argument(
        "--keep-repeats",
        action="store_true",
        help="Retain separate calculations on identical geometry",
    )
    subset.add_argument(
        "--xyz", action="store_true", help="Write a positions-only XYZ file for each row"
    )
    subset.add_argument(
        "--extxyz",
        action="store_true",
        help="Write frames.extxyz with energies, aligned forces and source credits when available",
    )
    subset.add_argument("--sha256", help="Optional expected manifest digest")

    def choose(name, help):
        c = sub.add_parser(name, help=help)
        c.add_argument("names", nargs="*", help="Source IDs or families")
        selection = c.add_mutually_exclusive_group()
        selection.add_argument(
            "--selection", type=Path, help="Use only the objects pinned by this build manifest"
        )
        selection.add_argument(
            "--v1",
            dest="selection",
            action="store_const",
            const=SOURCES / "v1.json",
            help="Use the bundled selection of verified v1 inputs",
        )
        c.add_argument("--first", type=int, help="Maximum objects per source")
        c.add_argument("--raw", type=Path, default=RAW)
        return c

    i = choose("list", "Show addressable inputs, without downloading")
    i.add_argument("--json", action="store_true")
    i.add_argument("--objects", action="store_true")
    f = choose("fetch", "Fetch pinned data, including interrupted shards")
    f.add_argument("--max-gb", type=gigabytes, required=True, help="Hard limit on new payload GB")
    f.add_argument("--reserve-gb", type=gigabytes, default=40 * GB)
    f.add_argument("--jobs", type=int, default=1, help="Concurrent HTTP transfers (default 1)")
    f.add_argument(
        "--prefix-mb", type=int, help="Limit to an initial byte range for archive inspection"
    )
    for name, desc in [
        ("build", "Create a normalized Parquet view of selected local inputs"),
        ("status", "Count source bytes, verified payloads and physical frames"),
    ]:
        q = choose(name, desc)
        q.add_argument("--data", type=Path, default=DATA)
        q.add_argument("--work", type=Path, default=ROOT / "built")
        q.add_argument("--prefix-mb", type=int)
        if name == "build":
            q.add_argument(
                "--every", type=int, default=64, help="Keep all focus data and ~1/N other rows"
            )
            q.add_argument(
                "--present", action="store_true", help="Only process locally available inputs"
            )
            q.add_argument("--batch-size", type=int, default=4096)
            q.add_argument("--workers", type=int, default=1, help="OC20 XZ decode workers")
            q.add_argument("--reserve-gb", type=gigabytes, default=40 * GB)
        else:
            q.add_argument(
                "--verify", action="store_true", help="Require selected inputs and recheck digests"
            )
            q.add_argument("--out", type=Path)
    return p


def listing(shards, args):
    out = {}
    for s in shards:
        if args.objects:
            out[s.key] = asdict(s)
        else:
            r = out.setdefault(s.source.id, {**asdict(s.source), "objects": 0, "bytes": 0})
            r["objects"] += 1
            r["bytes"] += s.size
    if args.json:
        print(json.dumps(list(out.values()), indent=2))
        return
    for name, r in out.items():
        if args.objects:
            print(f"{name:70s} {r['size']:>16,} {r['checksum']}")
        else:
            print(
                f"{name:25s} {r['family']:12s} {r['role']:10s} {r['objects']:4d} files {r['bytes'] / GB:9.4f} GB {r['license']}"
            )
    print(f"{len(shards)} remote objects. {sum(s.size for s in shards):,} source bytes.")


def binary_cell(value):
    """Retain byte strings such as compressed session receipts in JSON Lines."""
    import base64

    if isinstance(value, bytes):
        return {"$base64": base64.b64encode(value).decode("ascii")}
    raise TypeError("Expected a JSON value or binary column")


def inspect_table(args):
    from .snapshot import Snapshot

    book = Snapshot(args.snapshot, sha256=args.sha256)
    if args.columns and (args.take is None or args.files):
        raise ValueError("Use --columns with --take when reading rows")
    if args.offset and args.take is None:
        raise ValueError("Use --offset with --take")
    if args.schema and args.take is not None:
        raise ValueError("Choose --schema or --take")
    if args.files:
        for path, _, _ in book.shards(args.config, args.split, offset=args.offset, take=args.take):
            print(path)
    elif args.schema:
        print(book.schema(args.config, args.split))
    elif args.take is not None:
        for batch in book.batches(
            args.config, args.split, columns=args.columns, offset=args.offset, take=args.take
        ):
            for row in batch.to_pylist():
                print(json.dumps(row, ensure_ascii=False, allow_nan=False, default=binary_cell))
    else:
        rows = book.tables(args.config, args.split)
        print(f"{'Configuration':30} {'Split':16} {'Rows':>13} {'Shards':>7} {'Bytes':>16}")
        for r in rows:
            print(
                f"{r['config']:30} {r['split']:16} {r['rows']:13,} {r['shards']:7,} {r['bytes']:16,}"
            )
        print("Manifest SHA-256", book.sha256)


def run(args):
    if args.command == "release":
        from . import distribution

        return distribution.run(args)

    if args.command == "installations":
        from . import installations

        return installations.run(args)
    if args.command == "rebuild":
        from . import rebuild_choices

        return rebuild_choices.run(args)
    if args.command == "mounting-repeats":
        from . import mounting_check

        return mounting_check.run(args)
    if args.command == "suggest-shim":
        from . import shim_lookup

        return shim_lookup.run(args)
    if args.command == "shims":
        from . import shim_results

        return shim_results.run(args)
    if args.command == "compare":
        from . import comparison

        return comparison.run(args)
    if args.command == "find":
        from . import guide

        return guide.show(args)
    if args.command == "download":
        from . import tables

        return tables.run(args)
    if args.command == "question":
        from .question import export

        record = export(
            args.snapshot,
            args.dest,
            split=args.split,
            row=args.row,
            question_id=args.id,
            sha256=args.sha256,
        )
        print(json.dumps(record["query"], indent=2))
        for key in ("question.json", "answer.json", "frames.extxyz", "selection.json"):
            print(args.dest / key)
        return
    if args.command == "score":
        return grade.run(args)
    if args.command == "exam":
        from .exam import create

        report = create(
            args.snapshot, args.dest, sections=args.sections, split=args.split, sha256=args.sha256
        )
        print(json.dumps(report, indent=2))
        return
    if args.command == "drive-set":
        from .drive_choices import build as build_choices

        info = build_choices(args.snapshot, args.dest, minimum=args.min_gain, sha256=args.sha256)
        print(json.dumps(info, indent=2))
        return
    if args.command == "repair-set":
        if args.torque:
            from .motor_set import build as build_motor

            info = build_motor(args.snapshot, args.dest, minimum=args.min_gain)
        elif args.with_self_play:
            from .repair_pool import build_pool

            info = build_pool(args.snapshot, args.dest, minimum=args.min_gain)
        else:
            from .repair_set import build

            info = build(args.snapshot, args.dest, sha256=args.sha256, minimum=args.min_gain)
        print(json.dumps(info, indent=2))
        return
    if args.command == "inspect":
        return inspect_table(args)
    if args.command == "verify":
        from .integrity import verify, verify_all

        if args.all:
            if args.index is None:
                raise ValueError("Use --index or --v1 to verify every snapshot")
            from .storage import folders

            result = verify_all(folders(args.snapshot, args.also), index=args.index)
        else:
            if args.also:
                raise ValueError("--also requires --all")
            result = verify(args.snapshot, sha256=args.sha256, index=args.index)
        print(json.dumps(result, indent=2))
        return
    if args.command == "pair":
        from .pair import export

        print(
            json.dumps(
                export(
                    args.snapshot,
                    args.dest,
                    table=args.table,
                    split=args.split,
                    row=args.row,
                    step=args.step,
                    codes=args.codes,
                    simulate=args.replay,
                    sha256=args.sha256,
                ),
                indent=2,
            )
        )
        return
    if args.command == "reducer":
        from . import reducer_view

        print(
            json.dumps(
                reducer_view.export(args.snapshot, args.output, sha256=args.sha256), indent=2
            )
        )
        return
    if args.command == "drift":
        from . import drift_view

        print(json.dumps(drift_view.export(args.snapshot, args.output, args.sha256), indent=2))
        return
    if args.command == "turns":
        from . import turns

        result = turns.export(args.snapshot, args.output, setup=args.setup, sha256=args.sha256)
        print(json.dumps(result, indent=2))
        return
    if args.command == "atlas":
        from . import atlas

        if (
            args.output.resolve().is_relative_to(args.snapshot.resolve())
            or args.output.exists()
            or args.output.is_symlink()
        ):
            raise ValueError("Choose a new file outside the dataset snapshot")
        data = atlas.sample(
            args.snapshot,
            split=args.split,
            include_audit=args.include_audit,
            limit=args.per_source,
            max_atoms=args.max_atoms,
            sha256=args.sha256,
        )
        print(json.dumps(atlas.render(data, args.output), indent=2))
        return
    if args.command == "mix":
        from .mix import build

        result = build(
            args.snapshot, args.dest, per_task=args.per_task, seed=args.seed, sha256=args.sha256
        )
        print(json.dumps({k: v for k, v in result.items() if k != "groups"}, indent=2))
        return
    if args.command in ("machines", "sft", "preferences", "carbon"):
        if args.command == "machines":
            from .machines import build

            options = {}
        elif args.command == "carbon":
            from .carbon import build

            options = {"reserve": args.reserve_gb}
        else:
            if args.command == "sft":
                from .sft import build
            else:
                from .preferences import build

            options = {"families": args.families}

        if args.report and any(
            args.report.resolve().is_relative_to(path.resolve())
            for path in (args.dest, args.snapshot)
        ):
            raise ValueError("Use a report outside both snapshots")
        result = build(args.snapshot, args.dest, sha256=args.sha256, card=args.card, **options)
        if args.report:
            atomic_json(args.report, result)
        print(result["sha256"], result["bytes"], "bytes")
        if args.command == "carbon":
            for split, counts in result["splits"].items():
                print(split, counts["frames"], "frames", counts["atoms"], "force vectors")
        elif args.command == "preferences":
            for family, info in result["leagues"].items():
                print(family, info["rows"], "preferences from", info["duels"], "duels")
        else:
            for split, counts in result["tasks"].items():
                print(split, sum(counts.values()), counts)
        return
    if args.command == "extract":
        from .lookup import extract

        report = extract(
            args.snapshot,
            args.dest,
            split=args.split,
            source=args.source,
            composition=args.composition,
            geometry=args.geometry,
            required=args.require,
            keep_repeats=args.keep_repeats,
            per_source=args.per_source,
            allow_suspect=args.allow_suspect_forces,
            ani_reference=args.ani_reference,
            limit=args.limit,
            seed=args.seed,
            xyz=args.xyz,
            extxyz=args.extxyz,
            sha256=args.sha256,
        )
        print(report["rows"], "rows", report["distinct"], "geometries")
        if report["ani_reference_rows"]:
            print(len(report["ani_reference_rows"]), "rows with original ANI forces")
        if report["suspect_force_rows"]:
            print("Warning, suspect ANI-2x force order. See suspect_force_rows in the selection.")
        if args.extxyz:
            print(args.dest / "frames.extxyz")
            print(args.dest / "CREDITS.txt")
        print(args.dest / "selection.json")
        return
    if args.command == "workspace":
        result = restore(
            args.snapshot,
            args.dest,
            args.tasks,
            args.splits,
            fields=args.fields,
            sha256=args.sha256,
        )
        print(json.dumps(result, indent=2))
        return
    catalog = Catalog.load(args.sources)
    if args.selection:
        from .selection import read

        catalog = read(catalog, args.selection)
        if not args.names and args.command == "build":
            # The CAD archive has a separate reader and normalization command.
            args.names = sorted(k for k, s in catalog.sources.items() if s.reader != "mmp")
            if not args.names:
                raise ValueError("Use nanollm build reference for a CAD-only selection")
    shards = list(catalog.select(args.names, first=args.first))
    if args.command == "list":
        listing(shards, args)
    elif args.command == "build":
        from .pipeline import build

        build(shards, args)
    elif args.command == "status":
        from .pipeline import coverage

        report = coverage(
            shards,
            args.raw,
            args.data,
            args.work,
            args.prefix_mb * 10**6 if args.prefix_mb else None,
            args.verify,
        )
        if args.out:
            atomic_json(args.out, report)
        print(json.dumps(report["totals"], indent=2))
    elif args.command == "fetch":
        if not args.names and not args.selection:
            raise ValueError("Choose sources to fetch with 'atompile list'")
        if args.prefix_mb is not None and args.prefix_mb < 1:
            raise ValueError("Prefix must be positive")
        fetch_all(
            shards,
            args.raw,
            Budget(args.max_gb, args.reserve_gb),
            prefix=args.prefix_mb * 10**6 if args.prefix_mb else None,
            jobs=args.jobs,
        )


def main():
    p = parser()
    args = p.parse_args()
    try:
        run(args)
    except (OSError, RuntimeError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
