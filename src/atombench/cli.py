"""Run AtomBench offline. Start with 'atombench show output.000' or 'atombench verify'."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__, edits, files, practice, runner, transfer_cli


def parser():
    p = argparse.ArgumentParser(
        prog="atombench",
        description=__doc__,
        epilog="No network, model or simulator is needed for scoring or replay. Practice results are public.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def task(name, help):
        cmd = commands.add_parser(name, help=help, description=help)
        cmd.add_argument("--json", action="store_true", help="Print the full record as JSON")
        return cmd

    task("list", "List events, controls and recorded players")
    task("verify", "Check all assets and reproduce practice and transfer results")
    task("board", "Compare practice scores for both presentation orders")
    for name, summary in [
        ("show", "Read a question without its answer"),
        ("explain", "Reveal the measured outcomes in the displayed order"),
    ]:
        q = task(name, summary)
        q.add_argument("id", help="For example output.000")
        q.add_argument("--rotated", action="store_true", help="Use the second presentation")
    for name, summary in [
        ("export", "Write the questions and human practice form without any grades"),
        ("review", "Write the answer key and offline results viewer"),
    ]:
        task(name, summary).add_argument("directory", type=Path, help="New directory")
    s = task("score", "Grade an original answer file and optionally the reordered one")
    s.add_argument("answers", type=Path)
    s.add_argument("--rotated", type=Path, metavar="FILE")
    s.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 after scoring if any answers are missing or invalid",
    )
    c = task("control", "Score a built-in baseline in both orders")
    c.add_argument("name", choices=practice.CONTROLS)
    r = task("replay", "Recover both answer files and scores from a published run")
    r.add_argument("player", help="See 'atombench list'. Use base for unmodified GPT-OSS.")
    r.add_argument("--save", type=Path, help="Write both answer files in a new directory")
    commands.add_parser("settings", help="Print example settings for a new model run")
    run = commands.add_parser(
        "run",
        help="Stream one prompt at a time on stdout and read one JSON answer per line on stdin",
    )
    run.add_argument("directory", type=Path, help="New run directory")
    run.add_argument(
        "--settings",
        required=True,
        type=Path,
        metavar="FILE",
        help="Run metadata from 'atombench settings', edited for your model",
    )
    inspect = task("inspect", "Verify a completed run, then calculate its scores and latency")
    inspect.add_argument("directory", type=Path)
    for name in edits.NAMES:
        transfer_cli.add(commands, name)
    return p


def _number(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def _table(result):
    primary = practice.PRIMARY
    rows = [
        f"{'Event':11} {'Valid':>9} {'Original':>10} {'Rotated':>10} {'Same move':>10}   Measure"
    ]
    for event, (field, label) in primary.items():
        scores = result["original"][event]
        count = f"{scores['valid']:g}/{scores['cases']}"
        other = result.get("rotated", {}).get(event, {}).get(field)
        agreement = result.get("consistency", {}).get(event, {}).get("same_action_rate")
        rows.append(
            f"{event:11} {count:>9} {_number(scores[field]):>10} {_number(other):>10} {_number(agreement):>10}   {label}"
        )
    status = result["original"]["forecast"]
    rows.append(
        "Forecast    Pass recall {}   Failure recall {}   Balanced accuracy {}   Brier {}".format(
            *[
                _number(status[k])
                for k in ("pass_recall", "failure_recall", "balanced_accuracy", "brier")
            ]
        )
    )
    for event, field, unit in (
        ("output", "floor_pN_nm", "pN nm"),
        ("light", "mass_Da", "Da"),
        ("diameter", "diameter_A", "Å"),
    ):
        v = result["original"][event]
        mean = v["mean_on_qualified"][field]
        rows.append(
            f"{event:11} {v['qualified']:g} qualified of {v['solvable']:g} solvable, mean over qualified  {_number(mean, 3)} {unit}"
        )
    for view, counts in result.get("issues", {}).items():
        if counts:
            rows.append(f"{view} issues    " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return "\n".join(rows)


def _board(scores):
    lines = []
    for view in practice.QUESTIONS:
        keys = list(next(iter(scores.values()))[view])
        lines.append(f"{view:28}" + "".join(f"{k:>10}" for k in keys))
        for name, values in scores.items():
            lines.append(f"{name:28}" + "".join(f"{values[view][k]:>10.4f}" for k in keys))
        lines.append("")
    return (
        "\n".join(lines) + "One primary measure per column. Use 'atombench list' for definitions."
    )


def _render(args, value, plain):
    if args.json:
        print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(plain)


def dispatch(args):
    cmd = args.command
    if cmd in edits.NAMES:
        return transfer_cli.dispatch(args, _render)
    if cmd == "settings":
        print(json.dumps(runner.EXAMPLE, indent=2))
    elif cmd == "run":
        settings = practice.grade.parse(files.response(args.settings))
        runner.collect(args.directory, runner.line_reply, settings)
    elif cmd == "inspect":
        book = runner.inspect(args.directory)
        ms = book["elapsed_ms"]
        name = book["run"]["settings"]["model"]
        _render(
            args,
            book,
            f"{name}    Median {ms['median']:.2f} ms    p95 {ms['p95']:.2f} ms\n"
            + _table(book["scores"]),
        )
    elif cmd == "verify":
        total = files.check_assets()
        notes = practice.verify()
        tests = {k: edits.track(k).verify() for k in edits.NAMES}
        extra = "".join(
            f"\n{name.title()} reproduced {x['recorded_decisions']:,} choices on {x['questions']} drawings."
            for name, x in tests.items()
        )
        _render(
            args,
            dict(version=__version__, assets=total, practice=notes, transfer=tests),
            f"AtomBench {__version__} verified {total} files.\n"
            f"Practice reproduced {notes['recorded_decisions']:,} decisions across {notes['recorded_players']} players "
            f"and checked {notes['controls']} controls.\n"
            f"{notes['questions']} questions plus {notes['rotated']} reordered prompts, {notes['events']} events.{extra}",
        )
    elif cmd == "list":
        events = {
            event: dict(primary=key, label=label, cases=practice.grade.COUNT[event])
            for event, (key, label) in practice.PRIMARY.items()
        }
        data = dict(
            version=__version__,
            track=practice.NAME,
            events=events,
            players=practice.NAMES,
            transfer={k: edits.track(k).objective for k in edits.NAMES},
            controls=practice.CONTROLS,
        )
        _render(
            args,
            data,
            "Public practice • original order\n"
            + "\n".join(
                f"{name:11} {item['cases']:>3}   {item['label']} ({item['primary']})"
                for name, item in events.items()
            )
            + "\n\nControls    "
            + ", ".join(practice.CONTROLS)
            + "\n\nRecorded players\n"
            + "\n".join(practice.NAMES)
            + "\n\nTransfer tests\n"
            + "\n".join(f"atombench {k} list    {v}" for k, v in data["transfer"].items()),
        )
    elif cmd == "board":
        scores = {name: practice.compact(practice.control(name)) for name in practice.CONTROLS}
        for name in practice.NAMES:
            scores[name] = practice.compact(practice.replay(name)[0])
        _render(args, scores, _board(scores))
    elif cmd in {"export", "review"}:
        sums = files.write_new(args.directory, practice.packet(cmd == "review"))
        _render(
            args,
            sums,
            f"Wrote {len(sums)} files to {args.directory}. Open "
            + ("review.html for answers." if cmd == "review" else "practice.html to play."),
        )
    elif cmd in {"show", "explain"}:
        view = "rotated" if args.rotated else "original"
        question = next((q for q in practice.questions(view) if q["id"] == args.id), None)
        if question is None:
            raise ValueError(f"Unknown question in {view} order. Try output.000.")
        if cmd == "show":
            _render(args, question, question["prompt"])
        else:
            detail = practice.explain(args.id, view)
            _render(
                args,
                detail,
                detail["prompt"]
                + "\n\nBest answer    "
                + ", ".join(detail["best"])
                + "\n"
                + json.dumps(detail["options"], indent=2, ensure_ascii=False, allow_nan=False),
            )
    else:
        if cmd == "control":
            result = practice.control(args.name)
        elif cmd == "replay":
            result, values = practice.replay(args.player)
            if args.save is not None:
                files.write_new(
                    args.save, dict(zip(practice.ANSWERS.values(), values, strict=True))
                )
        elif cmd == "score":
            orig = files.response(args.answers)
            other = files.response(args.rotated) if args.rotated is not None else None
            result = practice.score(orig, other)
        else:
            raise ValueError("Unknown command")
        _render(args, result, _table(result))
        if cmd == "score" and args.strict and any(result["issues"].values()):
            return 1
    return 0


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        status = dispatch(args)
    except (ValueError, OSError, RecursionError) as e:
        p.error(str(e))
    if status:
        raise SystemExit(status)
