"""Try 96 neighboring-tooth forecast panels using only the Python standard library."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atombench import files
from atompile import tooth_forecasts as f

ROOT = Path(__file__).resolve().parents[2] / "reports"
INPUTS = {
    "three-neighbors-plan.json": "c5b1aaf1c7504b42abcade89e64a846ffd8824204703f799a2958ab5349f3517",
    "opposite-teeth-plan.json": "fead97fba7fbd8884e2ec6da6e147c87d054c90eecbcbdb8c9230d58db88079c",
    "opposite-teeth.json.gz": "5570e0c3b3953af5106a567f93cb4689e4255b57a5cd14721ee654d551b2fa27",
}
SCORES = {
    "tooth-forecasts.json": "ffedf6208848c99c9e7b7163c8b89bc4df34a59d05f84e9302569971e16d3796",
    "three-neighbors.json.gz": "e27dde215784cb584a9d31ea419c7a1e7ab454aeff17a785aab6b3f10c9bd9d6",
    "tooth-grades.json": "cc5f3b9c1b085ea69a1e12b4568df9d3ba099437452566fbcb84d1f7ae53b873",
}
INSTRUCTIONS = (
    "Each panel starts an 8:16 carbon gear pair in reverse from rest under prescribed speed at opening 0. "
    "Replace X and Y in the wheel with the first and third characters of each listed cut. "
    "The middle digit stays fixed. These are sites 8, 9 and 10, counting from zero. "
    "Brake ratings are in pN nm at target speed. Predict 1 for a pass on both time steps and 0 otherwise. "
    "Earlier labels come from different wheels at this brake. In the answer file, give one 16-character "
    "binary string per panel, in the displayed cut order. Keep all IDs and make just one submission."
)


def get(name):
    pins = INPUTS | SCORES
    if name not in pins:
        raise ValueError("These results have not been released yet")
    return f.official(ROOT, name, pins[name])


def layouts():
    return get("three-neighbors-plan.json")


def practice(mode):
    earlier = f.historical(get("opposite-teeth-plan.json"), get("opposite-teeth.json.gz"))
    return f.questions(layouts(), earlier, mode)


def packet(questions):
    def lines(rows):
        return b"".join(files.encode(row) + b"\n" for row in rows)

    template = [dict(id=row["id"], answer="?" * 16) for row in questions]
    return {
        "instructions.txt": (INSTRUCTIONS + "\n").encode(),
        "questions.jsonl": lines(questions),
        "answers.jsonl": lines(template),
    }


def details(mode, answers):
    y, disputes = f.decisions(layouts(), get("three-neighbors.json.gz"))
    return dict(
        mode=mode,
        step_disagreements=disputes,
        submission=files.digest(f.encode(answers)),
        **f.score(y, answers),
    )


def verify():
    outcomes = get("tooth-grades.json")
    forecast = get("tooth-forecasts.json")
    direct = get("three-neighbors.json.gz")
    expected = f.evaluate(layouts(), direct, forecast)
    if any(files.encode(outcomes[key]) != files.encode(v) for key, v in expected.items()):
        raise ValueError("The measured score has changed")
    for mode in f.MODES:
        for key in f.PLAYERS:
            y = f.assigned(key, mode, forecast)
            if f.decode(f.encode(y)) != y:
                raise ValueError("Invalid archived responses")
    return dict(verified=True, panels=96, held=1152, shown=384, primary=expected["primary"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    show = sub.add_parser("show")
    show.add_argument("index", type=int, choices=range(96), metavar="INDEX")
    export = sub.add_parser("export")
    export.add_argument("folder", type=Path)
    test = sub.add_parser("check")
    test.add_argument("path", type=Path)
    for cmd in (show, export):
        cmd.add_argument("--mode", choices=f.MODES, default="examples")
    if SCORES:
        mark = sub.add_parser("score")
        mark.add_argument("path", type=Path)
        replay = sub.add_parser("replay")
        replay.add_argument("model", choices=f.PLAYERS)
        for cmd in (mark, replay):
            cmd.add_argument("--mode", choices=f.MODES, default="examples")
        sub.add_parser("verify")
    args = parser.parse_args(argv)
    try:
        if args.op == "show":
            doc = dict(instructions=INSTRUCTIONS, question=practice(args.mode)[args.index])
        elif args.op == "export":
            doc = files.write_new(args.folder, packet(practice(args.mode)))
        elif args.op == "check":
            raw = f.decode(files.response(args.path))
            doc = dict(valid=True, answers=len(raw), submission=files.digest(f.encode(raw)))
        elif args.op == "score":
            doc = details(args.mode, f.decode(files.response(args.path)))
        elif args.op == "replay":
            doc = details(args.mode, f.assigned(args.model, args.mode, get("tooth-forecasts.json")))
        else:
            doc = verify()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(doc, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
