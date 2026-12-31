"""Play the 512 follow-up drawings using the original AtomBench Launch scoring rules.

Use Python 3.11+ from the root of the checkout with PYTHONPATH=src.
No optional libraries, model weights, simulator, training files or network access.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from pathlib import Path

from atombench import files, launch, transfer
from atompile.practice import parse

RULE = "882c6f32d56a55fac619014d5048fd0eed85453f2790a080650dbbca50ab9812"
PINS = {
    "drawings": "4d09f6110d97dbd431134154352aec8a544c3b31ddc0f7203faf2e59bc37ee66",
    "initial": "5de958ca40ae137c66fa1fbb3222fb05f95cb24fdab7566545be95e70f76e40f",
    "choices": "f207e32b6c7ae3a99fd6149b6a332974e6e63c1fa86d8ddc3eb612f4e3765e37",
    "alternatives": "5e27f2b858b1cc80155a3857a3ea6c4745de0e26300e2bf146d2174755a6ce58",
    "results": "43e7e59ca0c73606d9930729934b187ad33a90e0c54cd8bcef144aeca217bc62",
}
COUNT = 512
GROUPS = 64
SIZE = COUNT // GROUPS
WIDTH = launch.WIDTH
LIMIT = 7_000_000
HERE = Path(__file__).resolve().parents[2] / "reports"


def read(name, sha, *, compressed=False):
    if name not in PINS or compressed and name not in {"initial", "alternatives"}:
        raise ValueError("Unknown source")
    path = HERE / ("neighbor-" + name + (".json.gz" if compressed else ".json"))
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError(f"Expected one original file for {name}")
    with path.open("rb") as src:
        raw = src.read(LIMIT + 1)
    if len(raw) > LIMIT or files.digest(raw) != sha:
        raise ValueError(f"Check the source revision for {name}")
    if compressed:
        with gzip.open(io.BytesIO(raw)) as src:
            raw = src.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError("Oversize panel")
    return parse(raw)


def report(name):
    item = read(name, PINS[name])
    if item["rules"] != RULE or name != "drawings" and item["plan"] != PINS["drawings"]:
        raise ValueError("Different starting panel")
    return item


def groups(name):
    info = report(name)
    initial = name == "initial"
    size = SIZE if initial else SIZE * WIDTH
    if (
        info["split"] != name
        or info["drawings"] != size * GROUPS
        or info["proposals"] != (None if initial else PINS["choices"])
    ):
        raise ValueError("Unexpected phase or count")
    blocks = read(name, info["archive"], compressed=True)
    if (
        len(blocks) != GROUPS
        or any(len(g) != size for g in blocks)
        or files.digest(files.encode(blocks)) != info["payload"]
    ):
        raise ValueError("Wrong order or incomplete batch")
    return [row for batch in blocks for row in batch], info


def observations():
    """Access only the public draft list and measurements of unedited drawings."""
    words = report("drawings")["drafts"]
    if len(words) != COUNT or len(set(words)) != COUNT:
        raise ValueError("Repeated or incomplete panel")
    raw, info = groups("initial")
    starts = []
    for i, (word, item) in enumerate(zip(words, raw, strict=True)):
        launch.edits(word)
        passed, _ = launch._mask(word, item)
        starts.append((f"neighbor.{i:03d}", word, passed))
    observed = [launch.instruction(w, m, training=True) for _, w, m in starts]
    if files.digest(files.encode(observed)) != info["prompts"]["observed"]:
        raise ValueError("Unexpected prompt content")
    return starts


def answer_key(starts):
    raw, _ = groups("alternatives")
    if len(starts) != COUNT:
        raise ValueError("Different panel size")
    return [
        [launch._mask(other, raw[i * WIDTH + j]) for j, other in enumerate(launch.edits(word))]
        for i, (_, word, _) in enumerate(starts)
    ]


def score(starts, answers, raw):
    questions = launch.prepare(starts)
    moves, problems = transfer.decode(raw, questions, WIDTH)
    summary = launch.evaluate(starts, answers, moves)
    return {"score": summary, "issues": problems}


def decisions():
    note = report("choices")
    if note["observed"] != PINS["initial"]:
        raise ValueError("Unknown feedback")
    picks = note["picks"]
    return {
        scenario: {**picks["controls"], **picks["cases"][scenario]["actions"]}
        for scenario in ("observed", "swapped")
    }


def verify(starts, answers):
    """Independently recover scores for every recorded player, including shifted reports."""
    note = report("results")
    if note["picks"] != PINS["choices"] or note["measurements"] != PINS["alternatives"]:
        raise ValueError("Different choice or measurement")
    oracle = [launch.best(m, row) for (_, _, m), row in zip(starts, answers, strict=True)]
    questions = launch.prepare(starts)
    result = {}
    for case, players in decisions().items():
        responses = {**players, "best": oracle}
        reference = note["cases"][case]["methods"]
        if len(players) != 42 or set(responses) != set(reference):
            raise ValueError("Missing models or estimates")
        checked = {}
        for player, moves in responses.items():
            submission = transfer.submit(questions, moves, WIDTH)
            got = score(starts, answers, submission)
            if got["issues"] or any(got["score"][k] != v for k, v in reference[player].items()):
                raise ValueError(f"Replay failed for {case} {player}")
            checked[player] = got["score"]["gain"]
        result[case] = checked
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="op")
    commands.add_parser("export", help="Only ungraded prompts").add_argument("folder", type=Path)
    commands.add_parser("show", help="Read a single prompt").add_argument("index", type=int)
    commands.add_parser("score", help="Use all 512 drawings as denominator").add_argument(
        "submission", type=Path
    )
    commands.add_parser("verify", help="Regrade every saved designer")
    replay = commands.add_parser("replay", help="Grade a recorded player")
    replay.add_argument("player")
    replay.add_argument(
        "--swapped", action="store_true", help="Use the next draft's report for the choice only"
    )
    args = p.parse_args(argv)
    try:
        starts = observations()
        questions = launch.prepare(starts)
        if args.op == "show":
            if not 0 <= args.index < COUNT:
                raise ValueError("Choose a drawing from 0 through 511")
            value = questions[args.index]
        elif args.op == "export":
            value = files.write_new(args.folder, {"questions.jsonl": transfer.lines(questions)})
        else:
            answers = answer_key(starts)
            if args.op == "score":
                value = score(starts, answers, files.response(args.submission))
            elif args.op == "replay":
                case = "swapped" if args.swapped else "observed"
                players = decisions()[case]
                if args.player not in players:
                    p.error("Choose from " + ", ".join(sorted(players)))
                value = score(
                    starts, answers, transfer.submit(questions, players[args.player], WIDTH)
                )
            else:
                value = verify(starts, answers)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
