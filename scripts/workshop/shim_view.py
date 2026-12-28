"""Build a self-contained inspection of the two-player Shims trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import guide
from atompile import shim_game as game
from atompile import shim_results as results
from atompile.fetch import digest
from atompile.snapshot import Snapshot

TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = Path("examples/assembly/shims.html")
ROLES = ("league", "supervised", "direct", "tester")
FIELDS = ("id", "candidate", "drive", "case", "admissible", "failures")


def starts(db):
    """Preserve the failure sets for each distinct build. No training sites outside the check."""
    lookup = {}
    faults = [[]]
    for split in ("test", "resolution", "train"):
        for batch in db.batches("measurements", split, columns=list(FIELDS)):
            for record in batch.to_pylist():
                if split == "train" and not "train.0004" <= record["id"] <= "train.0131":
                    continue
                key = tuple(record[k] for k in FIELDS[:4])
                reasons = record["failures"]
                if (
                    key in lookup
                    or not isinstance(reasons, list)
                    or bool(reasons) == record["admissible"]
                ):
                    raise ValueError("Invalid or duplicated launch")
                if reasons not in faults:
                    faults.append(reasons)
                lookup[key] = faults.index(reasons)
    return lookup, faults


def matrix(row, lookup):
    """Pop once per physical candidate. Expand any aliases back to the six choices."""
    results.check_game(row)
    runs = {}
    for j in set(row["candidate"]):
        runs[j] = [
            lookup.pop((row["id"], j, drive, case), None)
            for drive in game.STARTS
            for case in game.CASES
        ]
    flags = [runs[j] for j in row["candidate"]]
    if (
        any(None in row for row in flags)
        or [[int(k == 0) for k in line] for line in flags] != row["passed"]
    ):
        raise ValueError("Missing reading or different pass decision")
    return flags


def installation(row, actions=None):
    request = game.request(row, "A")
    return dict(
        normalized=request["normalized"],
        installation=request["installation"],
        machines=[[b[k] for k in ("span", "axial", "clock")] for b in row["machines"]],
        picks=(
            [[actions[k, seed]["action"] for k in ROLES] for seed in results.SEEDS]
            if actions is not None
            else []
        ),
        panels={},
    )


def payload(folder):
    pin = guide.read()["editions"]["shims"]["manifest"]
    db = Snapshot(folder, sha256=pin)
    chosen = digest(Path("reports/shims-choices.json"))
    expected = json.loads(Path("reports/shims.json").read_bytes())
    check = json.loads(Path("reports/shim-resolution.json").read_bytes())
    if (
        expected["choices"] != chosen
        or results.resolution(db)["torque"]["rate"] != check["primary"]
    ):
        raise ValueError("Unmatched predictions or training repeats")
    groups = results.read(db)
    lookup, faults = starts(db)
    policies = [installation(row, answers) for row, answers in groups["test"]]
    paired = {}
    for stage, items in groups.items():
        estimate = results.summarize(items)["paired"]["league-supervised"]
        if expected["panels"][stage]["paired"]["league-supervised"]["score"] != estimate:
            raise ValueError("Different comparison from the report")
        paired[stage] = estimate
        for i, (row, _) in enumerate(items):
            policies[i]["panels"][stage] = matrix(row, lookup)
    coarse = list(game.training(folder, sha256=pin))[4:132]
    controls = []
    for a, b in zip(coarse, results.rows(db, "games", "resolution"), strict=True):
        if results.association(a) != results.association(b):
            raise ValueError("Different finer-step game")
        site = installation(a)
        for row in (a, b):
            site["panels"][row["stage"]] = matrix(row, lookup)
        controls.append(site)
    if lookup or len(controls) != 128 or len(policies) != 256:
        raise ValueError("Missing sites or extra starts")
    return dict(
        manifest=pin,
        choices=chosen,
        seeds=results.SEEDS,
        labels=faults,
        deployment=policies,
        training=controls,
        paired=paired,
        flips=check["primary"],
    )


def render(data):
    source = TEMPLATE.read_text()
    marker = "__SHIMS_JSON__"
    if source.count(marker) != 1:
        raise ValueError("Need a single Shims data block")
    inline = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = source.replace(marker, inline)
    if len(page.encode()) > 1_000_000:
        raise ValueError("Shims page exceeded its size budget")
    return page


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("artifacts/tables/shims"))
    p.add_argument("--output", type=Path, default=PAGE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = payload(args.archive)
    page = render(data)
    if args.verify or args.output.exists():
        if args.output.read_text() != page:
            raise ValueError("Different Shims page")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(page)
    print(args.output, len(page.encode()), "bytes", len(data["labels"]), "verdict patterns")


if __name__ == "__main__":
    main()
