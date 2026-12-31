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
COUNT = 2048
GROUPS = 128
SIZE = COUNT // GROUPS
WIDTH = launch.WIDTH
LIMIT = 24_000_000
HERE = Path(__file__).resolve().parents[2] / "reports"


def read(name, sha, *, compressed=False):
    if name not in PINS or compressed and name != "initial":
        raise ValueError("Unknown source")
    path = HERE / ("protected-" + name + (".json.gz" if compressed else ".json"))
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
    size = SIZE
    if info["split"] != name or info["drawings"] != size * GROUPS or info["proposals"] is not None:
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


def score(starts, answers, raw):
    """Keep each question in the denominator. A missing edit does not roll back any faults."""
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="op")
    commands.add_parser("export", help="Only ungraded prompts").add_argument("folder", type=Path)
    commands.add_parser("show", help="Read a single prompt").add_argument("index", type=int)
    try:
        args = p.parse_args(argv)
        starts = observations()
        questions = prepare(starts)
        if args.op == "show":
            if not 0 <= args.index < COUNT:
                raise ValueError("Choose a drawing from 0 through 2047")
            value = questions[args.index]
        else:
            value = files.write_new(args.folder, {"questions.jsonl": transfer.lines(questions)})
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
