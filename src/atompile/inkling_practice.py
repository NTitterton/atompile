"""Score one extra checkpoint without changing the original practice roster."""

from __future__ import annotations

from pathlib import Path

from . import practice as scorer
from . import practice_compare as comparison
from . import practice_scores as packet

PIN = "abf52d423fffc11acc34c3a28adf04d15e02a42be2610df92b29d3e63dee11e3"
CONFIG = Path("configs/inkling-practice.json")
RECORD = Path("reports/inkling-practice.json")
REPEAT = Path("reports/inkling-practice-replay.json")
RESULT = Path("reports/inkling-practice-scores.json")
EXAMPLES = (
    Path("examples/benchmark/inkling.jsonl"),
    Path("examples/benchmark/inkling-rotated.jsonl"),
)


def settings():
    b = CONFIG.read_bytes()
    if packet.sha(b) != PIN:
        raise ValueError("Changed extra benchmark participant")
    spec = scorer.parse(b)
    if spec["questions"] != scorer.RECEIPT or spec["prompts"] != packet.N:
        raise ValueError("Different benchmark")
    return spec


def entries(rows, logits):
    def one(question, values):
        letter = packet.choose(values)
        result = dict(id=question["id"], answer=scorer.LETTERS[letter])
        if question["event"] == "forecast":
            result["probability"] = scorer.probability(values)
        return result

    return [dict(view=q["view"], logits=v, **one(q, v)) for q, v in zip(rows, logits, strict=True)]


def seal(rows, records):
    if len(rows) != packet.N or len(records) != packet.N:
        raise ValueError("Incomplete practice predictions")
    known = entries(rows, [r["logits"] for r in records])
    if packet.encode(known) != packet.encode(records):
        raise ValueError("Answer does not match the prompt or six scores")
    return packet.sha(packet.encode(records))


def read(path, sha):
    data = path.read_bytes()
    if len(data) > 1_100_000 or packet.sha(data) != sha:
        raise ValueError("Changed prediction file")
    record = scorer.parse(data)
    cfg = settings()
    if (
        record["plan"] != PIN
        or record["checkpoint"] != cfg["revision"]
        or record["packet"] != scorer.RECEIPT
        or record["tokens"] != cfg["encoding"]
        or record["logits"] != packet.N * 6
        or seal(packet.questions(), record["records"]) != record["history"]
    ):
        raise ValueError("Wrong participant or prompts")
    return record


def compare(first, repeat):
    if first["pass"] != "record" or repeat["pass"] != "replay":
        raise ValueError("Expected independent inference runs")
    keys = ("checkpoint", "packet", "plan", "tokens", "code", "runtime", "logits")
    if any(first[k] != repeat[k] for k in keys):
        raise ValueError("Different model or runtime")
    delta = []
    shifted = 0
    for a, b in zip(first["records"], repeat["records"], strict=True):
        if (a["view"], a["id"]) != (b["view"], b["id"]):
            raise ValueError("Different questions in the two passes")
        shifted += a["answer"] != b["answer"]
        delta.extend(abs(x - y) for x, y in zip(a["logits"], b["logits"], strict=True))
    return dict(
        identical=first["history"] == repeat["history"],
        decisions=len(first["records"]),
        matched_logits=delta.count(0.0),
        maximum_difference=max(delta),
        different_answers=shifted,
    )


def lines(data, view):
    if view not in scorer.ORDERS:
        raise ValueError("Unexpected prompt order")
    return [
        packet.encode({k: v for k, v in r.items() if k in ("id", "answer", "probability")})
        for r in data["records"]
        if r["view"] == view
    ]


def results(items, data):
    submissions = [lines(data, k) for k in scorer.ORDERS]
    score = scorer.evaluate(items, *submissions)
    answers = {}
    for view, raw in zip(scorer.ORDERS, submissions, strict=True):
        group, issues = scorer.submission(raw, items, view)
        if issues or score["issues"][view]:
            raise ValueError("Invalid practice submission")
        answers[view] = group
    return answers, tuple(b"\n".join(r) + b"\n" for r in submissions)


def grade(record, replay, answers, gpt, proof):
    first, second = read(RECORD, record), read(REPEAT, replay)
    audit = compare(first, second)
    if not audit["identical"]:
        raise ValueError("Different Inkling predictions between runs")
    base, data = packet.load(gpt)
    packet.verify_replay(base, gpt, proof)
    raw = comparison.ANSWERS.read_bytes()
    info = scorer.parse(raw)
    if (
        packet.sha(raw) != answers
        or info["packet"] != scorer.RECEIPT
        or info["scorer"] != packet.sha(Path(scorer.__file__).read_bytes())
    ):
        raise ValueError("Wrong practice key")
    items = scorer.load(comparison.KEY, info["key_sha256"])
    _, stock, _ = comparison.evaluate(items, packet.questions(), data, "base")
    model, texts = results(items, first)
    baseline = comparison.rule(items)
    return dict(
        version="inkling-practice-comparison-1",
        packet=scorer.RECEIPT,
        plan=PIN,
        record=record,
        replay=replay,
        verification=audit,
        answers=answers,
        gpt=gpt,
        proof=proof,
        implementation=packet.sha(Path(__file__).read_bytes()),
        inkling=comparison.collect(items, [model]),
        gpt_oss=comparison.collect(items, [stock]),
        simple=comparison.collect(items, [baseline]),
        inkling_minus_gpt=comparison.changes(items, [stock], [model]),
        inkling_minus_rule=comparison.changes(items, [baseline], [model]),
    ), texts
