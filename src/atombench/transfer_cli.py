"""Command-line interface for one move per drawing."""

from __future__ import annotations

import json
from pathlib import Path

from atompile.practice import parse

from . import edits, files, runner


def add(commands, name):
    test = edits.track(name)
    root = commands.add_parser(name, help=test.objective, description=test.objective)
    tasks = root.add_subparsers(dest="action", required=True, metavar="COMMAND")

    def task(action, help):
        p = tasks.add_parser(action, help=help, description=help)
        if action != "run":
            p.add_argument("--json", action="store_true", help="Show the complete record")
        if action in {"replay", "board"} and name == "interiors":
            p.add_argument(
                "--shared",
                action="store_true",
                help="Use the alternative shared-context evaluation",
            )
        return p

    task("list", "List the rules and recorded players")
    for action, help in (
        ("show", "Read one question without any outcomes"),
        ("explain", "Reveal all measured choices and the hindsight control"),
    ):
        task(action, help).add_argument("id", help="ID of a drawing")
    task("export", "Write the prompts without outcomes").add_argument("directory", type=Path)
    p = task("replay", "Grade a recorded player and check against the archived scores")
    p.add_argument("player", help=f"See atombench {name} list")
    p.add_argument("--save", type=Path, help="Write answers.jsonl into a new directory")
    p = task("score", "Grade one JSON Lines file")
    p.add_argument("answers", type=Path)
    p.add_argument("--strict", action="store_true", help="Exit 1 if the submitted file has errors")
    task("board", "Compare the archived choices")
    task("verify", "Recompute every player score and check the prompt hash")
    p = task("run", "Read one JSON reply per prompt from standard input")
    p.add_argument("directory", type=Path, help="New run directory")
    p.add_argument("--settings", required=True, type=Path, help="Start with atombench settings")
    task("inspect", "Verify and grade a completed attempt").add_argument("directory", type=Path)


def _table(value):
    if value["track"] == "launch":
        t = value["test"]
        lines = [
            f"{t['valid']}/{t['requests']} valid decisions. Mean passing starts gained {t['mean']:+.4f} after fallback, {t['mean_raw']:+.4f} before.",
            f"Better {t['better']}    Same {t['same']}    Worse {t['worse']}    Best improving edit {t['best_positive']}/{t['improvable']}",
            f"Kept edits gained {t['accepted_new']} starts and lost {t['accepted_losses']}. Net {t['gain']} of {t['possible']} available.",
        ]
    else:
        lines = [
            f"{'Grid':10} {'Family':9} {'Valid':>8} {'Reward':>10} {'Pass':>7} {'Feasible':>9} {'Unresolved':>11}"
        ]
        for view, groups in value["grids"].items():
            for name, x in groups.items():
                valid = f"{x['valid']}/{x['wheels']}"
                lines.append(
                    f"{view:10} {name:9} {valid:>8} {x['reward']:>10.5f} {x['passes']:>7} {x['feasible']:>9} {x['unresolved']:>11}"
                )
        lines.append(
            "Primary reward uses the original grid. The same moves are graded on the shifted grid."
        )
    if value["issues"]:
        lines.append(
            "Answer errors    " + ", ".join(f"{k} {v}" for k, v in value["issues"].items())
        )
    return "\n".join(lines)


def _board(name, values):
    headers = {
        "interiors": ["Reward", "Passes", "Shift reward", "Shift passes"],
        "launch": ["Mean gain", "Raw change", "Better", "Worse", "Lost starts"],
    }[name]
    lines = [f"{'Player':32}" + "".join(f"{col:>14}" for col in headers)]
    for key, row in values.items():
        lines.append(
            f"{key:32}"
            + "".join(f"{v:>14.5f}" if isinstance(v, float) else f"{v:>14}" for v in row.values())
        )
    lines.append("Best uses hindsight. Each row represents one set of decisions.")
    return "\n".join(lines)


def dispatch(args, render):
    cmd = args.action
    test = edits.track(args.command)
    shared = getattr(args, "shared", False)
    if cmd == "run":
        settings = parse(files.response(args.settings))
        runner.collect(args.directory, runner.line_reply, settings, track=test.name)
        return 0
    if cmd == "inspect":
        value = runner.inspect(args.directory, track=test.name)
        ms = value["elapsed_ms"]
        plain = (
            f"{value['run']['settings']['model']}    Median {ms['median']:.2f} ms    p95 {ms['p95']:.2f} ms\n"
            + _table(value["scores"])
        )
    elif cmd == "verify":
        value = test.verify()
        plain = f"Verified {value['questions']} questions, {value['options']:,} edits, {value['recorded_decisions']:,} recorded choices and the hindsight control."
    elif cmd == "list":
        value = dict(
            track=test.name,
            primary=test.objective,
            missing=test.penalty,
            packet=test.packet,
            drawings=test.game.N,
            edits=test.game.WIDTH,
            first=test.questions()[0]["id"],
            players=list(test.votes()),
            hindsight="best",
        )
        plain = (
            f"{test.objective}\n{test.penalty}\n{value['drawings']} drawings, {value['edits']} edits each. Try {value['first']}.\n\nPlayers and controls (best uses hindsight)\n"
            + "\n".join(value["players"])
        )
    elif cmd == "board":
        value = test.board(shared)
        plain = _board(test.name, value)
    elif cmd == "export":
        value = files.write_new(args.directory, test.export())
        plain = f"Wrote {len(value)} files to {args.directory}. Give the player only the prompt for each drawing."
    elif cmd == "show":
        _, value = test.question(args.id)
        plain = value["prompt"]
    elif cmd == "explain":
        value = test.explain(args.id)
        plain = (
            value["prompt"]
            + "\n\n"
            + json.dumps({k: v for k, v in value.items() if k != "prompt"}, indent=2)
        )
    elif cmd == "score":
        value = test.score(files.response(args.answers))
        plain = _table(value)
    elif cmd == "replay":
        value, rows = test.replay(args.player, shared=shared)
        if args.save is not None:
            files.write_new(args.save, {"answers.jsonl": rows})
        plain = _table(value)
    else:
        raise ValueError("Unknown task")
    render(args, value, plain)
    return int(cmd == "score" and args.strict and bool(value["issues"]))
