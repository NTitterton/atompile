"""Portable first-choice exam on 960 placements. Keep question and reward files separate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import grade, resources

from . import turn_arrays as ta
from . import turn_metrics as tm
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
    command = sub.add_parser("export", help="Write blind prompts and 75 legal choices per line")
    command.add_argument("out", type=Path, help="New JSON Lines file")
    command = sub.add_parser(
        "choose", help="Write a comparison policy without reading motion results"
    )
    command.add_argument("out", type=Path, help="New JSON object matching request IDs to codes")
    command.add_argument(
        "--code", default="220", help="Same legal code on every request, default 220"
    )


def run(a):
    if a.operation == "export":
        export(a.out)
    elif a.operation == "choose":
        save(a.out, fixed(questions(), a.code))
    else:
        raise ValueError("Unknown operation")
    print("960 requests across three gear pairs written to", a.out)
