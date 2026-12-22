"""Portable first-choice exam on 960 placements. Keep question and reward files separate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import grade, resources

from . import fast_command
from . import turn_arrays as ta
from . import turn_metrics as tm
from . import turn_models as models
from .coordinate_inputs import parse as parse_request

FILE = resources.DRIVE_PREVIEW.with_name("turn-questions.parquet")
QUESTIONS = "d6e5c73e9e5c595213c38dc0fc69f79b077515153e022202c916be4f33a724e7"
INTERVAL = {"draws": 8192, "seed": 183672, "percentiles": [5, 95]}


def parquet(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Different Full Turns table")
    return pq.ParquetFile(pa.BufferReader(raw)).read(use_threads=False)


def questions():
    """Read the printed briefs and split assignments without opening any outcomes."""
    table = parquet(FILE, QUESTIONS)
    if table.schema != ta.PROMPT or table.num_rows != ta.SIZES["test"]:
        raise ValueError("Wrong question schema or count")
    rows = table.to_pylist()
    for row in rows:
        request = parse_request(row["prompt"])
        fields = json.loads(row["details"])
        if (
            request.mesh != row["mesh"]
            or request.pitch != fields["pitch"]
            or request.load != fields["load"]
            or ta.fingerprint(row["prompt"]) != row["id"]
            or row["cohort"] != ("reserved" if row["position"] > 26 else "earlier")
        ):
            raise ValueError("Invalid placement request")
    if (
        len({r["id"] for r in rows}) != len(rows)
        or len(tm.cells(rows)) != 24
        or sum(r["cohort"] == "reserved" for r in rows) != 336
    ):
        raise ValueError("Changed evaluation partition")
    return rows


def export(path):
    """Omit the experiment order within each cell and the reservation indicator."""
    content = "".join(
        json.dumps(dict(id=r["id"], prompt=r["prompt"], codes=ta.CODES), ensure_ascii=False) + "\n"
        for r in questions()
    )
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        f.write(content)


def parse(raw, rows):
    values = grade._load(raw)
    if not isinstance(values, dict) or any(
        not isinstance(k, str) or k not in ta.CODES for k in values.values()
    ):
        raise ValueError("Use a JSON object of request IDs to legal three-character strings")
    return tm.picks(rows, values)


def save(path, answers):
    raw = json.dumps(answers, indent=2, allow_nan=False) + "\n"
    parse(raw, questions())
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        f.write(raw)


def fixed(rows, code):
    if code not in ta.CODES:
        raise ValueError("Choose one of the 75 three-character codes")
    return {r["id"]: code for r in rows}


def game(rows, table):
    outcomes = ta.unpack("cycles", table, [r["id"] for r in rows])
    return ta.Game(tuple(rows), outcomes["delivery"], outcomes["passed"])


def compare(measured, left, right, *, interval=INTERVAL):
    """Pair whole requests at fixed gear, load, speed. Include zeros for all failures."""

    def panel(indices):
        subset = ta.Game(
            tuple(measured.questions[i] for i in indices),
            measured.delivery[indices],
            measured.passed[indices],
        )
        p = tm.Panel.create(subset, interval)
        a, b = left[indices], right[indices]
        _, x = p.outcome(a)
        _, y = p.outcome(b)
        rewards = ta.duel(x, y)
        return dict(
            candidate=p.summary(a),
            opponent=p.summary(b),
            difference=p.compare(a, b),
            matches=dict(
                wins=int((rewards > 0).sum()),
                ties=int((rewards == 0).sum()),
                losses=int((rewards < 0).sum()),
                mean_reward=float(rewards.mean()),
            ),
            attainable=tm.baseline(subset),
        )

    tm.choices(measured, left)
    tm.choices(measured, right)
    if measured.delivery.shape[-1] != len(ta.CASES):
        raise ValueError("Use the four full-cycle trials")
    selected = np.array(
        [i for i, q in enumerate(measured.questions) if q["cohort"] == "reserved"], dtype=np.intp
    )
    if not len(selected):
        raise ValueError("Missing reserved questions")
    return dict(
        conditions=list(ta.CASES),
        interval=interval,
        reserved=panel(selected),
        all=panel(np.arange(len(measured))),
    )


def configure(parser):
    sub = parser.add_subparsers(dest="operation", required=True)
    from . import turn_grader, turn_head

    turn_grader.configure(sub)
    fast_command.configure(sub)
    turn_head.configure(sub)
    command = sub.add_parser("export", help="Write blind prompts and 75 legal choices per line")
    command.add_argument("out", type=Path, help="New JSON Lines file")
    command.add_argument(
        "--disjoint", action="store_true", help="Seven options on each of 336 requests"
    )
    command = sub.add_parser(
        "choose", help="Write a comparison policy without reading motion results"
    )
    command.add_argument("out", type=Path, help="New JSON object matching request IDs to codes")
    command.add_argument(
        "--disjoint",
        action="store_true",
        help="Use seven options per request, default first legal code",
    )
    strategy = command.add_mutually_exclusive_group()
    strategy.add_argument(
        "--code", help="Same legal code on every request, default 220 for the unrestricted exam"
    )
    strategy.add_argument(
        "--policy",
        choices=(*models.PLAYERS, *fast_command.SCREENS),
        help="Use a trained player or rank by the interpolated motion estimates",
    )
    single = sub.add_parser(
        "design", help="Rank physical mounting positions from one printed request"
    )
    single.add_argument("--policy", choices=models.PLAYERS, required=True)
    source = single.add_mutually_exclusive_group()
    source.add_argument("--index", type=int, default=1, help="Request number, from 1 to 960")
    source.add_argument("--prompt", type=Path, help="Plain text of a single placement request")
    single.add_argument("--top", type=int, default=3, help="Suggestions to return, from 1 to 75")
    single.add_argument("--json", action="store_true")
    simulate = sub.add_parser(
        "simulate", help="Play a new placement duel with fresh CPU simulations and a C11 compiler"
    )
    simulate.add_argument(
        "out", type=Path, help="New directory for measurements and loaded structures"
    )
    source = simulate.add_mutually_exclusive_group()
    source.add_argument("--request", type=Path, help="Placement brief JSON, default S8-S16 example")
    source.add_argument(
        "--state", type=Path, help="A placement observation from record_turn_state.py"
    )
    source.add_argument(
        "--index",
        type=int,
        help="Rebuild request 1 to 960. This also enables GPT-OSS replay policies on either side.",
    )
    simulate.add_argument(
        "--left",
        default="short-league",
        help="A code, mechanical policy with optional +screen, +league or +mean, or a replay policy with --index or --state",
    )
    simulate.add_argument("--right", default="220", help="A legal XYZ code or trained policy")
    simulate.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    simulate.add_argument("--refine", action="store_true", help="Repeat with a 2.5 fs step")
    simulate.add_argument("--json", action="store_true")


def run(a):
    if a.operation == "score":
        from . import turn_grader

        return turn_grader.run(a)
    if a.operation in ("replay", "expand"):
        from . import turn_head

        return turn_head.run(a)
    if a.operation == "estimate":
        return fast_command.run(a)
    if a.operation in {"export", "choose"} and a.disjoint:
        from . import disjoint

        if a.operation == "export":
            disjoint.write(a.out, prompts=True)
        else:
            if a.policy in fast_command.SCREENS:
                raise ValueError("The fast screen uses a separate full-menu budget")
            if a.code is not None:
                raise ValueError(
                    "Each disjoint menu differs. Omit --code to choose the first option."
                )
            disjoint.write(a.out, a.policy)
        print("336 requests with seven placements each written to", a.out)
        return
    if a.operation == "export":
        export(a.out)
    elif a.operation == "choose":
        rows = questions()
        if a.policy in fast_command.SCREENS:
            choices = fast_command.decisions(rows, a.policy)
        elif a.policy:
            choices = models.decisions(rows, a.policy)
        else:
            choices = fixed(rows, "220" if a.code is None else a.code)
        save(a.out, choices)
    elif a.operation == "simulate":
        from . import turn_live

        result = turn_live.simulate(
            a.out,
            path=a.request,
            index=a.index,
            state=a.state,
            left=a.left,
            right=a.right,
            workers=a.workers,
            refined=a.refine,
        )
        if a.json:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(result["prompt"])
            print()
            for side in ("left", "right"):
                p = result[side]
                if p.get("center_masked"):
                    print(
                        side.capitalize(), "used zero features for the unavailable center reading."
                    )
                if "probes" in p:
                    print(
                        side.capitalize(), "tested", ", ".join(p["order"]), "and chose", p["code"]
                    )
            print(result["short_trials"], "short trials and", result["trajectories"], "long trials")
            print("Step     Player     Code    Passes    Mean delivery    Failed conditions")
            for suite in result["measurements"]:
                for name in ("left", "right"):
                    key = result[name]["code"]
                    y = suite["placements"][key]
                    bad = [
                        c + " (" + ", ".join(r["failed"]) + ")"
                        for c, r in y["trials"].items()
                        if r["failed"]
                    ]
                    print(
                        f"{1000 * suite['dt_ps']:g} fs     {name:7s}    {key}     {y['passes']}/4       {y['mean']:7.2%}          {', '.join(bad) or 'None'}"
                    )
                print(f"Left player reward {suite['left_reward']:+.4f}")
            print("Installation reports and available initial poses written to", a.out)
        return
    elif a.operation == "design":
        if a.prompt is not None:
            text = a.prompt.read_text(encoding="utf8").rstrip("\r\n")
        else:
            if not 1 <= a.index <= ta.SIZES["test"]:
                raise ValueError("Choose a request number between 1 and 960")
            text = questions()[a.index - 1]["prompt"]
        result = models.design(text, a.policy, a.top)
        if a.json:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(text)
            print("\nCode   Spacing (Å)   Axial (Å)   Tooth offset   Policy probability")
            for row in result["ranked"]:
                print(
                    f"{row['code']}    {row['span_angstrom']:11.2f}   {row['axial_angstrom']:9.2f}   {row['tooth_offset']:12d}   {row['probability']:17.2%}"
                )
            print(
                "Probabilities describe model choices. Run a mechanical test to measure performance."
            )
        return
    else:
        raise ValueError("Unknown operation")
    print("960 requests across three gear pairs written to", a.out)
