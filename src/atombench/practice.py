"""Seven public events. Grading delegates to the frozen scorer from the original trial."""

from __future__ import annotations

import gzip
import math
from functools import cache

from atompile import practice as grade
from atompile import practice_scores as recorded

from .files import CREDIT, EXAMPLES, SHA256, digest, read, report

NAME = "practice"
NAMES = (*recorded.POLICIES, "inkling")
CONTROLS = grade.BASELINES
PRIMARY = {
    "output": ("exact_best_rate", "Best torque under budget"),
    "light": ("exact_best_rate", "Lightest compliant pair"),
    "diameter": ("exact_best_rate", "Smallest working follower"),
    "forecast": ("accuracy", "Exact launch status"),
    "mount": ("all_eight_rate", "All eight starts pass"),
    "repair": ("change", "Score gain over draft"),
    "exchange": ("score", "Reliability score"),
}
QUESTIONS = {"original": "questions.jsonl", "rotated": "rotated.jsonl"}
ANSWERS = {"original": "answers.jsonl", "rotated": "reordered.jsonl"}
DOCUMENT = """AtomBench 1.0 • Public practice

One attempt per prompt. Give the model only the prompt field in each JSON Lines
record, in file order, with no history, tools, examples or feedback. Do not use
the answer key, review or published answers during an attempt. Complete the
original file before trying the rotated file. Each attempt is independent.

Return one JSON object per line. The following choices illustrate the format.
{"id":"output.000","answer":"A"}
{"id":"forecast.000","answer":"E","probability":0.3}

Use the displayed letters A to F. The optional probability applies only to
Forecast and is the probability of passing. Missing, invalid or repeated IDs
cannot earn credit. Score the two separate output files from any folder.
atombench score answers.jsonl --rotated reordered.jsonl

For human practice, open practice.html offline. Submit its answer exports.
The seven example questions belong to the original 384.

New questions and measurements © 2026 Nick Titterton, CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
Based on Tom Moore’s Diamond Machine Parts. Retain the accompanying notice.
https://github.com/NTitterton/atompile/blob/v1.0.0/docs/atombench.md
"""


@cache
def questions(view):
    if view not in QUESTIONS:
        raise ValueError("Choose original or rotated")
    raw = read(EXAMPLES + QUESTIONS[view])
    info = report("practice-questions")
    if SHA256["reports/practice-questions.json"] != grade.RECEIPT or digest(raw) != info[view]:
        raise ValueError("Unexpected question packet")
    rows = [grade.parse(line) for line in raw.splitlines()]
    ids = {
        f"{event}.{i:03d}"
        for event, n in grade.COUNT.items()
        for i in range(n)
        if view == "original" or event != "forecast"
    }
    if (
        len(rows) != len(ids)
        or {q["id"] for q in rows} != ids
        or any(
            q["view"] != view
            or q["event"] != q["id"].split(".")[0]
            or set(q) != {"event", "id", "prompt", "view"}
            or not q["prompt"]
            for q in rows
        )
    ):
        raise ValueError("Different prompt inventory")
    return rows


def packet(review=False):
    """Reading a prompt packet does not read predictions or the key."""
    if review:
        return {
            "review.html": read(EXAMPLES + "review.html"),
            "key.json": read(EXAMPLES + "key.json"),
            "Diamond_Machine_Parts.LICENSE": read(CREDIT),
            "README.txt": DOCUMENT.encode(),
        }
    return {
        **{name: read(EXAMPLES + name) for name in (*QUESTIONS.values(), "practice.html")},
        "Diamond_Machine_Parts.LICENSE": read(CREDIT),
        "README.txt": DOCUMENT.encode(),
    }


@cache
def key():
    files = report("practice-answers")
    raw = read(EXAMPLES + "key.json")
    if (
        files["key_sha256"] != digest(raw)
        or files["packet"] != grade.RECEIPT
        or files["scorer"] != digest(read("src/atompile/practice.py"))
    ):
        raise ValueError("The scorer, key and packet must be from the same study")
    return grade.validate(grade.parse(raw))


@cache
def players():
    """Verify the archived unrounded GPT-OSS scores before recovering any choices."""
    rows = questions("original") + questions("rotated")
    receipt = report("practice-players")
    replay = report("practice-replay")
    blob = gzip.decompress(read("reports/practice-predictions.json.gz"))
    history = grade.parse(blob)
    codes = recorded.validate_scores(history, rows)
    if (
        digest(blob) != receipt["history"]
        or receipt["packet"] != grade.RECEIPT
        or recorded.encode(history) != blob
        or digest(recorded.encode(codes)) != receipt["decisions"]
        or replay["record"] != SHA256["reports/practice-players.json"]
        or any(
            receipt[k] != replay[k] for k in ("history", "prefix", "decisions", "count", "logits")
        )
        or receipt["count"] != len(rows) * len(recorded.POLICIES)
        or receipt["logits"] != 6 * receipt["count"]
    ):
        raise ValueError("Decision audit failed")
    return rows, history


def predictions(name):
    if name == "inkling":
        return (read(EXAMPLES + "inkling.jsonl"), read(EXAMPLES + "inkling-rotated.jsonl"))
    if name not in recorded.POLICIES:
        raise ValueError("Use 'atombench list' for recorded players")
    rows, history = players()
    return tuple(
        b"\n".join(recorded.submission(rows, history, name, view)) + b"\n" for view in grade.ORDERS
    )


def score(raw, other=None):
    return grade.evaluate(key(), raw.splitlines(), None if other is None else other.splitlines())


def control(name):
    if name not in CONTROLS:
        raise ValueError("Unknown control")
    return grade.compare(key(), {}, {}, method=name)


def _agree(a, b):
    """Allow libm rounding of probability errors, never missing fields or changed counts."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_agree(a[k], b[k]) for k in a)
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-14)
    return a == b


def replay(name):
    values = predictions(name)
    result = score(*values)
    if name == "inkling":
        old = report("inkling-practice-scores")["inkling"]
        expected = {
            "consistency": old["consistency"],
            "issues": {view: {} for view in grade.ORDERS},
        }
        for view in grade.ORDERS:
            expected[view] = {
                k: {a: b for a, b in row.items() if a != "letters"} for k, row in old[view].items()
            }
    else:
        expected = report("practice-scores")["scores"][name]
    if not _agree(result, expected):
        raise ValueError(f"Replay differs from archived scores for {name}")
    return result, values


def compact(result):
    return {
        view: {name: scores[PRIMARY[name][0]] for name, scores in result[view].items()}
        for view in grade.ORDERS
        if view in result
    }


def verify():
    controls = report("practice-scores")["controls"]
    if not _agree({name: control(name) for name in CONTROLS}, controls):
        raise ValueError("Control totals changed")
    for name in NAMES:
        _, values = replay(name)
        if name == report("practice-scores")["example"]["player"]:
            for k, raw in zip(ANSWERS.values(), values, strict=True):
                if raw != read(EXAMPLES + k):
                    raise ValueError("Example is not the archived submission")
    return dict(
        events=len(PRIMARY),
        questions=len(questions("original")),
        rotated=len(questions("rotated")),
        recorded_players=len(NAMES),
        recorded_decisions=recorded.N * len(NAMES),
        controls=len(CONTROLS),
        questions_sha256=grade.RECEIPT,
        answer_key_sha256=SHA256[EXAMPLES + "key.json"],
    )


def explain(qid, view):
    """Reveal all outcomes in displayed order only when explicitly asked."""
    q = next((row for row in questions(view) if row["id"] == qid), None)
    if q is None:
        raise ValueError(f"Unknown question in {view} order")
    item = next(item for item in key() if item["id"] == qid)
    result = dict(q, best=[], options={})
    if "draft" in item:
        result["draft"] = item["draft"]
    for i, letter in enumerate(grade.LETTERS):
        index = grade.physical(i, view)
        if index in grade.best(item):
            result["best"].append(letter)
        result["options"][letter] = item["choices"][index]
    return result
