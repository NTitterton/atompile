"""Print a direct model's submitted decisions or compare them with a completed public run."""

import argparse
import json
import runpy
import sys
from pathlib import Path

from atompile import direct_grades as g
from atompile.fetch import digest

d = g.d
HERE = Path(__file__).resolve().parent
PINS = {
    "gpt-oss": "41129c5a7ed0ce2c17d67db2dbbfe20daa54c163a4b73dfb96f50a9f6ba5c223",
    "inkling": "64bf76b4bc533f42d442a82de16164839c617e1fbbdb1f6b580e2702899cf86d",
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    export = cmd.add_parser("answers")
    export.add_argument("event", choices=[v.event for v in d.e.EVENTS.values()])
    compare = cmd.add_parser("compare")
    compare.add_argument("folder", type=Path)
    for choice in (compare, export):
        choice.add_argument("--model", choices=d.MODELS, default="gpt-oss")
        choice.add_argument(
            "--player", default=None, help="base, supervised, fixed, league or a phase-seed key"
        )
        choice.add_argument("--sha256", help="Explicit trusted direct response digest")
    for key in ("record", "verify", "score"):
        q = cmd.add_parser(key)
        q.add_argument("--gpt-oss")
        q.add_argument("--inkling")
    args = p.parse_args(argv)
    events = runpy.run_path(str(HERE / "events.py"))
    try:
        if args.action in ("answers", "compare"):
            model = args.model
            h = args.sha256 or PINS.get(model)
            if not h:
                p.error("Provide the trusted hash of the direct model receipt")
            player = args.player or ("base" if model == "inkling" else "league")
            if args.action == "compare":
                report = g.compare(events, args.folder, model, h, player)
                print(json.dumps(report, allow_nan=False, indent=2))
                return
            task = args.event
            rows = events["packet"](task)[2]
            replies = g.series(
                task.replace("-", "_"), rows, {model: g.archive.open_record(model, h)}
            )
            key = f"{model}/{player}"
            if key not in replies:
                p.error("Unknown player")
            sys.stdout.buffer.write(replies[key])
            return
        pins = {
            k: v for k, v in zip(d.MODELS, (args.gpt_oss, args.inkling), strict=True) if v
        } or PINS
        if args.action != "score" and set(pins) != set(d.MODELS):
            p.error("Record the full score only with both verified models")
        grade = g.score(events, pins)
        if args.action == "score":
            print(json.dumps(grade, allow_nan=False, sort_keys=True))
            return
        raw = d.e.files.encode(grade)
        if args.action == "record":
            with g.SCORE.open("xb") as f:
                f.write(raw)
        if g.SCORE.is_symlink() or g.SCORE.read_bytes() != raw:
            raise ValueError("Different scores on replay")
        print(digest(g.SCORE), grade["primary"])
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
