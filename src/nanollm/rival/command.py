"""Inspect a running pair, try up to two edits and keep the best measured build."""

from __future__ import annotations

import json
from pathlib import Path

POLICIES = ("base", "sft", "league", "random", "gain", "preference", "reset")


def configure(parser):
    parser.add_argument(
        "dest", type=Path, help="New folder for poses, readings and the next prompt"
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--request", type=Path, help="JSON with machine and installation in physical units"
    )
    src.add_argument(
        "--resume",
        type=Path,
        help="Previous session.json. Try the next edit on the most recent build",
    )
    src.add_argument(
        "--example", type=Path, help="Replay fixed actions from the repair model's example.json"
    )
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        help="Action source in --example (defaults to the principal policy)",
    )
    parser.add_argument(
        "--edits",
        nargs="+",
        metavar="DIGITS",
        help="One or two 18-digit edits, e.g. 005000059005007000",
    )
    target_option(parser)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument(
        "--refine", action="store_true", help="Recheck the selected machine at 5 fs"
    )


def target_option(parser):
    parser.add_argument(
        "--on-repeat",
        type=Path,
        metavar="REQUEST",
        help="If the second build repeats either prior one, aim one edit at this machine. Keep the current installation",
    )


def target(path):
    """Read only an ordinary, checked physical request. Discard its installation."""
    from . import bench

    return None if path is None else bench.request(read(Path(path)))[0]


def decision(opening, current, code, aim):
    """Describe exactly which command came from the user or model and what we ran."""
    from . import program, retry

    move = program.Edit.parse(code)
    chosen = retry.redirect(opening, current, move, aim)
    return dict(
        target=aim.program,
        proposed=code,
        used=str(chosen),
        repeated=move.apply(current) in (opening, current),
        changed=chosen != move,
    )


def submit(history, code, simulate, aim, record):
    """All entry points use the same optional rule for the second attempt only."""
    from . import session

    if aim is not None and history.attempts == session.LIMIT - 1:
        note = decision(history.first, history.current[0], code, aim)
        record["on_repeat"] = note
        if note["changed"]:
            print("Repeated build. Proposed", code, "using", note["used"], "toward", aim.program)
        code = note["used"]
    history.append(code, simulate=simulate)
    return code


def read(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("Unexpectedly large repair record")
    return json.loads(path.read_bytes())


def start(args):
    from atompile import resources
    from atompile.fetch import digest

    from . import bench, portable, program, session

    session.configure()
    edits = [str(program.Edit.parse(k)) for k in (args.edits or [])]
    if args.policy and not args.example or args.example and edits:
        raise ValueError("Use --policy with --example only. A recorded example supplies both edits")
    if args.example or args.resume:
        path = args.example or args.resume
        data = read(path)
        key = args.policy or next(
            (k for k in ("league", "gain", "reset") if isinstance(data, dict) and k in data), None
        )
        if args.example and (not isinstance(data, dict) or key not in data):
            raise ValueError("Missing policy in the recorded example")
        prior = portable.replay(data[key]["session"] if args.example else data)
        if args.example:
            if data[key]["agent"] != key or not prior.finished:
                raise ValueError("Expected a complete session from the named policy")
            edits = [v["edit"] for v in prior.record()["candidates"][1:]]
            provenance = dict(
                kind="replayed_actions",
                policy=key,
                example_sha256=digest(path),
                index=data[key]["index"],
                original_choice=prior.choice,
            )
        else:
            if not edits or len(edits) + prior.attempts > session.LIMIT:
                raise ValueError("Supply only the remaining one or two edits")
            provenance = dict(kind="manual", prior_sha256=digest(path))
        return prior.first, prior.installation, edits, data if args.resume else None, provenance
    if len(edits) > session.LIMIT:
        raise ValueError("There are only two repair attempts")
    default = resources.DRIVE_PREVIEW.parents[2] / "examples/briefs/repair.json"
    build, stress = bench.request(read(args.request or default))
    return build, stress, edits, None, dict(kind="manual")


def run(args):
    from . import bench, session

    if args.dest.exists() or args.dest.is_symlink():
        raise FileExistsError("Use a new directory for the simulation")
    build, stress, edits, previous, source = start(args)
    aim = target(args.on_repeat)
    prior = len(previous["candidates"]) - 1 if previous else 0
    if aim is not None and prior + len(edits) != session.LIMIT:
        raise ValueError("--on-repeat needs a second edit, including any resumed attempt")
    if source["kind"] == "replayed_actions":
        print("Starting from saved commands. New measurements can change the selected build.")
    with bench.simulator(args.workers) as simulator:
        history = bench.experiment(simulator, build, stress, [], previous=previous)
        for code in edits:
            submit(history, code, simulator, aim, source)
        check = bench.check_winner(history, simulator) if args.refine else None
    report = bench.write(args.dest, history, check=check, source=source)
    bench.summary(history, report)
    if not history.finished:
        print("Next prompt", args.dest / "prompt.txt")
    print("Simulation record", args.dest / "session.json")
