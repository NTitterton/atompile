"""Grade two fixed policies on one installation at a time, after both have committed."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import disjoint as dj
from . import turn_arrays as ta
from . import turn_exam as exam


def pair(rows, candidate, against, seven):
    parse = dj.parse if seven else exam.parse
    a = parse(Path(candidate).read_bytes(), rows)
    if against is None:
        defaults = dj.decisions(rows) if seven else exam.fixed(rows, "220")
        b = parse(json.dumps(defaults), rows)
    else:
        b = parse(Path(against).read_bytes(), rows)
    return a, b


def write_trials(path, game, links, a, b):
    """One row per requested condition, including both players and all failed attempts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        fields = ["code", "passed", "delivery", "motion"]
        w.writerow(
            [
                "id",
                "cohort",
                "mesh",
                "load_pn_nm",
                "pitch_ps",
                "condition",
                *[f"{side}_{k}" for side in ("candidate", "opponent") for k in fields],
            ]
        )
        for i, r in enumerate(game.questions):
            brief = json.loads(r["details"])
            head = [r["id"], r["cohort"], r["mesh"], brief["load"], brief["pitch"]]
            for j, condition in enumerate(ta.CASES):
                row = [*head, condition]
                for k in (a[i], b[i]):
                    at = i, k, j
                    row.extend(
                        [
                            ta.CODES[k],
                            int(game.passed[at]),
                            float(game.delivery[at]),
                            int(links[at]),
                        ]
                    )
                w.writerow(row)


def score(candidate, against=None, *, table, sha256, disjoint=False, trials=None):
    """Validate each answer against the exported questions before reading the referee table."""
    all_rows = exam.questions()
    rows = dj.questions() if disjoint else all_rows
    left, right = pair(rows, candidate, against, disjoint)
    grades = exam.parquet(Path(table), sha256)
    data = ta.unpack("cycles", grades, [q["id"] for q in all_rows])
    game = ta.Game(tuple(all_rows), data["delivery"], data["passed"])
    links = data["motion"]
    if disjoint:
        game = dj.subset(game, rows)
        selection = np.asarray([q["cohort"] == "reserved" for q in all_rows])
        links = links[selection]
        allowed = dj.mask(rows)
        links_used = links[allowed]
        if np.unique(links_used).size != links_used.size:
            raise ValueError("Reused simulation in the disjoint panel")
        report = dj.compare(game, left, right)
    else:
        links_used = links
        report = exam.compare(game, left, right)
    if trials is not None:
        write_trials(trials, game, links, left, right)
    return dict(
        questions=exam.QUESTIONS,
        ledger=sha256,
        menu=dj.PIN if disjoint else None,
        distinct_motions=int(np.unique(links_used).size),
        **report,
    )


def describe(result):
    lines = []
    for tag, label in (
        ("reserved", "Reserved requests"),
        ("all", "All requests, including earlier studies"),
    ):
        if tag not in result:
            continue
        group = result[tag]
        ref = group["attainable"]
        lines.append(f"{label}   {ref['requests']} requests with {ref['actions']} options each")
        lines.append("Player         Delivery     All four      Passes     Mean worst case")
        for side in ("candidate", "opponent"):
            value = group[side]
            complete = f"{value['perfect']}/{value['requests']}"
            total = f"{value['passed']}/{4 * value['requests']}"
            lines.append(
                f"{side.title():12s} {value['delivery']['requests']:10.2%} {complete:>12s} {total:>11s} {value['worst']:17.2%}"
            )
        delta = group["difference"]["delivery"]
        lo, hi = delta["interval"]
        lines.append(
            f"Paired delivery difference {100 * delta['requests']:+.2f} percentage points "
            f"(90% interval {100 * lo:+.2f} to {100 * hi:+.2f})"
        )
        lines.append(
            f"Mean duel reward {group['matches']['mean_reward']:+.5f}. "
            f"{ref['possible']} requests have a choice that passes all four trials."
        )
        lines.append(
            f"Delivery from a uniform choice {ref['uniform']['delivery']:.2%}. "
            f"Best in hindsight {ref['oracle']['delivery']:.2%}."
        )
        lines.append("")
    return "\n".join(lines).rstrip()


GRADES = exam.FILE.with_name("turn-grades.parquet")
SHA256 = "5d782193994c97bf7e10b301a604d4578c44fcc2b0e20842356c5b03ebb448cb"


def configure(sub):
    cmd = sub.add_parser("score", help="Compare committed answers on all four complete-cycle tests")
    cmd.add_argument("candidate", type=Path, help="JSON object of IDs and three-digit answers")
    cmd.add_argument(
        "--against",
        type=Path,
        help="Opponent answers, default 220 or first legal restricted choice",
    )
    cmd.add_argument(
        "--disjoint",
        action="store_true",
        help="Use the seven-option panel of 336 reserved requests",
    )
    cmd.add_argument(
        "--trials", type=Path, help="New CSV with both players' codes and individual outcomes"
    )
    cmd.add_argument(
        "--json", action="store_true", help="Print scores and paired differences as JSON"
    )


def run(a):
    result = score(
        a.candidate, a.against, table=GRADES, sha256=SHA256, disjoint=a.disjoint, trials=a.trials
    )
    if a.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        print(describe(result))
        if a.trials:
            print("\nSaved individual trials to", a.trials)
