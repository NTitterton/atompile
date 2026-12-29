"""Read practice decisions independently of the GPT-OSS training environment."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

from . import practice as s

FAMILIES = ("shims", "rebuild", "sectors")
ROLES = ("supervised", "direct", "league")
SEEDS = (2731503, 2731504, 2731505)
POLICIES = (
    "base",
    *(f"{family}.{seed}-{role}" for family in FAMILIES for seed in SEEDS for role in ROLES),
)
N = 672
HOME = Path("examples/benchmark")
REPORT = Path("reports/practice-players.json")
RAW = Path("reports/practice-predictions.json.gz")
REPLAY = Path("reports/practice-replay.json")
INPUTS = Path("reports/practice-questions.json")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def questions(home=HOME, receipt=INPUTS):
    raw = receipt.read_bytes()
    if sha(raw) != s.RECEIPT:
        raise ValueError("Changed question receipt")
    info = s.parse(raw)
    rows = []
    for k, name in zip(s.ORDERS, ("questions", "rotated"), strict=True):
        raw = (home / (name + ".jsonl")).read_bytes()
        if sha(raw) != info[k]:
            raise ValueError("Changed public observations")
        for line in raw.splitlines():
            r = s.parse(line)
            if r["view"] != k or set(r) != {"event", "id", "view", "prompt"}:
                raise ValueError("Wrong practice data")
            rows.append(r)
    if len(rows) != N or len({(q["view"], q["id"]) for q in rows}) != N:
        raise ValueError("Unexpected practice inventory")
    return rows


def choose(scores):
    if (
        not isinstance(scores, list)
        or len(scores) != 6
        or not all(
            type(v) is float and math.isfinite(v) and abs(v) <= 3.4028234663852886e38
            for v in scores
        )
    ):
        raise ValueError("Expected six finite scores")
    try:
        if list(struct.unpack("<6f", struct.pack("<6f", *scores))) != scores:
            raise ValueError("Scores changed precision")
    except OverflowError as err:
        raise ValueError("Outside float32") from err
    return max(range(6), key=scores.__getitem__)


def validate_scores(data, records):
    if set(data) != {"ids", "scores"} or set(data["scores"]) != set(POLICIES):
        raise ValueError("Different player roster")
    if data["ids"] != [[q["view"], q["id"]] for q in records] or len(records) != N:
        raise ValueError("Different prompt order")
    codes = {}
    for key in POLICIES:
        values = data["scores"][key]
        if not isinstance(values, list) or len(values) != N:
            raise ValueError("Wrong decision count")
        codes[key] = [choose(v) for v in values]
    return codes


def submission(records, data, policy, view):
    if policy not in POLICIES or view not in s.ORDERS:
        raise ValueError("Unknown policy or order")
    result = []
    for q, scores, position in zip(records, data["scores"][policy], data["ids"], strict=True):
        if position != [q["view"], q["id"]]:
            raise ValueError("Wrong record order")
        if q["view"] != view:
            continue
        record = dict(id=q["id"], answer=s.LETTERS[choose(scores)])
        if q["event"] == "forecast":
            record["probability"] = s.probability(scores)
        result.append(encode(record))
    return result


def load(pin, *, report=REPORT, raw=RAW):
    meta = report.read_bytes()
    if sha(meta) != pin:
        raise ValueError("Changed prediction record")
    note = s.parse(meta)
    with gzip.open(raw) as f:
        blob = f.read(4_000_001)
    if len(blob) > 4_000_000 or sha(blob) != note["history"] or note["packet"] != s.RECEIPT:
        raise ValueError("Different model scores")
    data = s.parse(blob)
    codes = validate_scores(data, questions())
    expected = dict(
        version="practice-designers-1",
        questions=N,
        policies=len(POLICIES),
        count=N * len(POLICIES),
        logits=6 * N * len(POLICIES),
        decisions=sha(encode(codes)),
    )
    if any(note.get(k) != v for k, v in expected.items()) or encode(data) != blob:
        raise ValueError("Different letter choices or totals")
    return note, data


def verify_replay(note, record, pin, path=REPLAY):
    raw = path.read_bytes()
    if sha(raw) != pin:
        raise ValueError("Changed replay receipt")
    observed = s.parse(raw)
    for field in ("history", "prefix", "decisions", "count", "logits"):
        if observed.get(field) != note[field]:
            raise ValueError("Different results on replay")
    if observed.get("version") != "practice-replay-1" or observed.get("record") != record:
        raise ValueError("Unexpected practice replay")
    return observed
