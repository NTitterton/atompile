"""Preserve. Keep every working start and fix at least one failure.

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

RULE = "5b9267791954416b9b767df39e80db915818b0d2316f287ad5f5a0223723cbe1"
PINS = {
    "drawings": "a4159284a87ba67a44cdd43139b7eb685e453849c75bee8bbd9539be48dd68a0",
    "initial": "2e4af3a578bde8332004fe4bde3c1ca1fdce10327700e246206ba825439c567e",
}
PINS.update(
    {
        "choices": "53ca0929b561c2a8fcc3875c3c587824b5598958ec04db29b24d9736fc3c2adc",
        "alternatives": "546179ce1e37ca81cdbeafa70f143c699359c488c0475fbe6851b77279711c19",
        "starts": "8f50dc4e51c5f44beb73582e0844a2e48e427eca41b2f566a7a1e126786890d5",
        "one-challenge-choices": "c79a2063ccf550d71e39e9cf06add4532bbc54eadf7775edaeb5ef2ab6368f8a",
        "one-challenge": "35b918018e7a2f645ff3d3574817b4f15fa6f3678044a98047348c804d533f97",
        "keep-every-pass": "4f115667c3072e0a86c62f3dd14e79a307915be72095807444d0f643141f8edc",
        "keep-every-pass-result": "81c77dca7ca0f36cf4261cfe62a03086a6a56025d6e3d30307add28f165c50f0",
    }
)
COUNT = 2048
GROUPS = 128
SIZE = COUNT // GROUPS
WIDTH = launch.WIDTH
LIMIT = 24_000_000
HERE = Path(__file__).resolve().parents[2] / "reports"


def read(name, sha, *, compressed=False):
    if name not in PINS or compressed and name not in ("initial", "alternatives"):
        raise ValueError("Unknown source")
    stem = name if name.startswith(("one-challenge", "keep-every-pass")) else "protected-" + name
    path = HERE / (stem + (".json.gz" if compressed else ".json"))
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
        starts.append((f"preserve.{i:04d}", word, passed))
    observed = [launch.instruction(w, m, training=True) for _, w, m in starts]
    if files.digest(files.encode(observed)) != info["prompts"]["observed"]:
        raise ValueError("Unexpected prompt content")
    return starts


def prompt(word, mask):
    task = launch.instruction(word, mask)
    edits = (
        (
            "Keep the change only for more passing starts.",
            "Keep every pass and fix a failed start.",
        ),
        (
            "Pick one edit to maximize total passes.",
            "Pick one edit. You win only if at least one 0 becomes a 1 and no 1 becomes a 0.",
        ),
    )
    for old, new in edits:
        if task.count(old) != 1:
            raise ValueError("Different original task wording")
        task = task.replace(old, new)
    return task


def prepare(starts):
    return [dict(id=key, prompt=prompt(w, m)) for key, w, m in starts]


def compare(before, after):
    if any(type(v) is not int or not 0 <= v < 1 << launch.STARTS for v in (before, after)):
        raise ValueError("Expected a pass bit for each start")
    recovered = (after & ~before).bit_count()
    broken = (before & ~after).bit_count()
    win = int(not broken and recovered > 0)
    return dict(
        wins=win,
        recovered=recovered,
        broken=broken,
        protected=win * recovered,
        net=recovered - broken,
    )


def score(starts, answers, raw, *, questions=None):
    """Keep each question in the denominator. Invalid answers get no credit."""
    if questions is None:
        questions = prepare(starts)
    moves, issues = transfer.decode(raw, questions, WIDTH)
    details = []
    if len(starts) != len(answers) or any(len(row) != WIDTH for row in answers):
        raise ValueError("Missing drawings or incomplete neighborhoods")
    for (_, _, before), outcomes, j in zip(starts, answers, moves, strict=True):
        if j is not None:
            details.append(compare(before, outcomes[j]))

    def total(k):
        return sum(row[k] for row in details)

    def count(fn):
        return sum(fn(r) for r in details)

    summary = dict(
        gears=len(moves),
        valid=len(details),
        invalid=len(moves) - len(details),
        wins=total("wins"),
        rate=total("wins") / len(moves),
        protected=total("protected"),
        improved=count(lambda x: x["net"] > 0),
        flat=count(lambda x: x["net"] == 0),
        worse=count(lambda x: x["net"] < 0),
        lost_any=count(lambda x: x["broken"] > 0),
        improved_but_broke=count(lambda x: x["net"] > 0 and x["broken"] > 0),
        positive=sum(max(0, r["net"]) for r in details),
        signed=total("net"),
        total_recovered=total("recovered"),
        total_broken=total("broken"),
        changes=total("recovered") + total("broken"),
    )
    return dict(score=summary, issues=issues)


def answer_key(starts):
    """Read all 48 edits in tooth order only after the submission has been recorded."""
    rows, _ = groups("alternatives")
    if len(starts) != COUNT:
        raise ValueError("Changed population")
    return [
        [launch._mask(v, rows[i * WIDTH + j])[0] for j, v in enumerate(launch.edits(word))]
        for i, (_, word, _) in enumerate(starts)
    ]


def decisions():
    first = report("choices")
    if first["observed"] != PINS["initial"]:
        raise ValueError("Different original report")
    players = first["actions"]
    if set(players) != {"observed", "swap_model", "swap_rule", "swap_both"} or any(
        len(panel) != 11 for panel in players.values()
    ):
        raise ValueError("Incomplete original responses")
    fixed = read("one-challenge-choices", PINS["one-challenge-choices"])
    explicit = read("keep-every-pass", PINS["keep-every-pass"])
    if (
        fixed["primary"] != PINS["choices"]
        or fixed["plan"] != PINS["drawings"]
        or explicit["plan"] != PINS["drawings"]
        or explicit["fit"] != first["fit"]
        or explicit["earlier"] != first["prompts"]["observed"]
        or len(explicit["actions"]) != 5
    ):
        raise ValueError("Different follow-up questions")
    return {**players, "explicit": explicit["actions"], "fixed": {"fixed": fixed["choices"]}}


def ceiling(starts, answers):
    moves = []
    successful = 0
    for (_, _, before), outcomes in zip(starts, answers, strict=True):
        protected = [compare(before, n)["protected"] for n in outcomes]
        successful += sum(gain > 0 for gain in protected)
        moves.append(protected.index(max(protected)))
    return moves, successful


def verify(starts, answers):
    primary = read("starts", PINS["starts"])
    extra = read("one-challenge", PINS["one-challenge"])
    explicit = read("keep-every-pass-result", PINS["keep-every-pass-result"])
    if (
        primary["picks"] != PINS["choices"]
        or primary["alternatives_report"] != PINS["alternatives"]
        or primary["observed"] != PINS["initial"]
        or extra["primary"] != PINS["starts"]
        or extra["fixed"] != PINS["one-challenge-choices"]
        or explicit["grade"] != PINS["starts"]
        or explicit["explicit"] != PINS["keep-every-pass"]
    ):
        raise ValueError("Different simulation release")
    expected = {
        **primary["methods"],
        "fixed": {"fixed": extra["policies"]["fixed"]},
        "explicit": {k: v["explicit"] for k, v in explicit["players"].items()},
    }
    questions = prepare(starts)
    result = {}
    for mode, players in decisions().items():
        result[mode] = {}
        if set(players) != set(expected[mode]):
            raise ValueError("Unexpected list of players")
        for player, moves in players.items():
            raw = transfer.submit(questions, moves, WIDTH)
            value = score(starts, answers, raw, questions=questions)
            grade = value["score"]
            reference = expected[mode][player]
            if (
                value["issues"]
                or grade["valid"] != COUNT
                or set(grade) != set(reference) | {"valid", "invalid"}
                or any(grade[k] != v for k, v in reference.items())
            ):
                raise ValueError(f"Different grade for {mode} {player}")
            result[mode][player] = grade["wins"]
    moves, count = ceiling(starts, answers)
    best = score(starts, answers, transfer.submit(questions, moves, WIDTH), questions=questions)[
        "score"
    ]
    if (
        best["wins"] != primary["best_protected_wins"]
        or best["protected"] != primary["best_protected_starts"]
        or count != primary["strict_wins"]
    ):
        raise ValueError("Different exhaustive maximum")
    return dict(
        wins=result, possible=best["wins"], protected=best["protected"], winning_actions=count
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="op")
    commands.add_parser("export", help="Only ungraded prompts").add_argument("folder", type=Path)
    commands.add_parser("show", help="Read a single prompt").add_argument("index", type=int)
    commands.add_parser("score", help="Use all 2,048 drawings as denominator").add_argument(
        "submission", type=Path
    )
    commands.add_parser("verify", help="Regrade every saved designer")
    replay = commands.add_parser("replay", help="Grade a recorded player")
    replay.add_argument("player")
    replay.add_argument(
        "--mode",
        choices=("observed", "swap_model", "swap_rule", "swap_both", "explicit", "fixed"),
        default="observed",
    )
    args = p.parse_args(argv)
    try:
        starts = observations()
        questions = prepare(starts)
        if args.op == "show":
            if not 0 <= args.index < COUNT:
                raise ValueError("Choose a drawing from 0 through 2047")
            value = questions[args.index]
        elif args.op == "export":
            value = files.write_new(args.folder, {"questions.jsonl": transfer.lines(questions)})
        else:
            answers = answer_key(starts)
            if args.op == "score":
                value = score(starts, answers, files.response(args.submission))
            elif args.op == "replay":
                case = args.mode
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
