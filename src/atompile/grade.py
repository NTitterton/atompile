"""Score one response per AtomPile prompt using Python's standard library alone."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

FORMAT = "atompile-exam-v1"
PROGRAMS = ("library", "powered")
SECTIONS = ("science", "local_forces", "placement", *PROGRAMS)
PAPERS = ("catalog.json", "Diamond_Machine_Parts.LICENSE")
OUTPUTS = ("prompts.jsonl", "key.jsonl", *PAPERS, "force-reference.json")
WEIGHTS = dict(gear=0.25, drive=0.25, bearing=0.30, science=0.20)
mean = statistics.fmean


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _reject(value):
    raise ValueError("Nonfinite JSON number")


def _load(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_reject)


def _file(folder, name, pin=None):
    path = folder / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file {name}")
    data = path.read_bytes()
    if pin is not None and hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f"Different SHA-256 for {name}")
    return data


def _rows(content):
    for index, line in enumerate(content.splitlines(), 1):
        row = _load(line)
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not re.fullmatch("[0-9a-f]{64}", row["id"])
        ):
            raise ValueError(f"Invalid ID at line {index}")
        yield row


def _answers(content):
    result = {}
    for row in _rows(content):
        if set(row) != {"id", "answer"} or row["id"] in result:
            raise ValueError("Expected one id and answer per prompt, without repeats")
        # No extraction from explanations or conversion from integers that lose leading zeros.
        answer = row["answer"]
        result[row["id"]] = answer.strip() if isinstance(answer, str) else None
    return result


def _choice(q, k, answer):
    options = q["choices"]
    if (
        not isinstance(options, list)
        or not all(isinstance(o, str) and o for o in options)
        or len(options) < 2
        or len(options) != len(set(options))
    ):
        raise ValueError("Invalid menu")
    valid = answer in options
    if q["section"] in ("science", "local_forces"):
        if k.get("answer") not in options:
            raise ValueError("Missing or illegal label")
        label = dict(valid=valid, correct=valid and answer == k["answer"], chance=1 / len(options))
        if q["section"] == "local_forces":
            values = k["alignment"]
            if len(values) != len(options) or any(not -1.000001 <= v <= 1.000001 for v in values):
                raise ValueError("Invalid force directions")
            label["alignment"] = values[options.index(answer)] if valid else -1.0
        return label
    j = options.index(answer) if valid else None
    n = k["trials"]
    utilities = k["utility"]
    passes = k["passes"]
    if (
        type(n) is not int
        or n <= 0
        or len(passes) != len(options)
        or len(utilities) != len(options)
        or any(type(v) is not int or not 0 <= v <= n for v in passes)
        or any(not -1.000001 <= v <= 1.000001 for v in utilities)
    ):
        raise ValueError("Invalid measured score table")
    result = dict(
        valid=valid,
        group=k["group"],
        trials=n,
        passes=passes[j] if valid else 0,
        possible=max(passes) == n,
        utility=utilities[j] if valid else -1.0,
        uniform=mean(utilities),
        best=max(utilities),
    )
    if q["section"] in PROGRAMS:
        work = k["work"]
        if (
            n != 4
            or len(options) != 16
            or len(work) != 16
            or any(not math.isfinite(w) for w in work)
        ):
            raise ValueError("Unexpected operating panel")
        result["work"] = work[j] if valid else 0.0
    return result


def _counts(rows):
    return dict(questions=len(rows), invalid=sum(not r["valid"] for r in rows))


def _accuracy(rows):
    return dict(
        **_counts(rows),
        correct=sum(r["correct"] for r in rows),
        accuracy=mean(r["correct"] for r in rows),
        uniform=mean(r["chance"] for r in rows),
    )


def _machine(rows):
    return dict(
        **_counts(rows),
        trials=sum(r["trials"] for r in rows),
        passes=sum(r["passes"] for r in rows),
        all_pass=sum(r["passes"] == r["trials"] for r in rows),
        solvable=sum(r["possible"] for r in rows),
        utility=mean(r["utility"] for r in rows),
        uniform_utility=mean(r["uniform"] for r in rows),
        best_utility=mean(r["best"] for r in rows),
    )


def _placement(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    detail = {name: _machine(values) for name, values in sorted(groups.items())}
    summary = _machine(rows)
    for name in ("utility", "uniform_utility", "best_utility"):
        summary[name] = mean(values[name] for values in detail.values())
    return dict(**summary, groups=detail)


def _program(rows, section):
    field = "target_work" if section == "powered" else "delivery"
    summary = {}
    for kind, reverse in (("familiar", False), ("reversed", True)):
        targets = [r for r in rows if (r["group"] == "S16-S8") == reverse]
        if targets:
            summary[kind] = dict(**_machine(targets), **{field: mean(r["work"] for r in targets)})
    return summary


def _paired(programs):
    """Change only the policy choice. Retain each panel's own motion and work definition."""
    left, right = (programs[panel] for panel in PROGRAMS)
    if left.keys() != right.keys():
        raise ValueError("Different paired requests")
    transfer = dict(library=[], powered=[])
    switches = 0
    paired = 0
    for uid, (p, k, a) in left.items():
        q, h, b = right[uid]
        if p["choices"] != q["choices"] or k["group"] != h["group"]:
            raise ValueError("Different paired menu or mesh")
        if a in p["choices"] and b in q["choices"]:
            paired += 1
            switches += int(a != b)
        transfer["library"].append(_choice(p, k, b))
        transfer["powered"].append(_choice(q, h, a))
    return dict(
        requests=len(left),
        both_valid=paired,
        changed=switches,
        fixed_speed_with_motor_answers=_program(transfer["library"], "library"),
        motor_with_fixed_speed_answers=_program(transfer["powered"], "powered"),
    )


def score(folder, responses, *, sha256=None):
    """Require one submission per ID. Illegal answers incur the full failed-trial penalty."""
    raw = _file(folder, "exam.json", sha256)
    doc = _load(raw)
    if (
        doc.get("format") != FORMAT
        or doc.get("split") not in ("validation", "test")
        or set(doc.get("files", {})) != set(OUTPUTS)
        or not all(
            isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
            for pin in doc["files"].values()
        )
    ):
        raise ValueError("Unexpected exam receipt")
    files = {name: _file(folder, name, pin) for name, pin in doc["files"].items()}
    response_text = responses.read_bytes()
    answers = _answers(response_text)
    results = defaultdict(lambda: defaultdict(list))
    programs = defaultdict(dict)
    counts = Counter()
    invalid = 0
    for q, k in zip(_rows(files["prompts.jsonl"]), _rows(files["key.jsonl"]), strict=True):
        uid = q["id"]
        section = q["section"]
        if (
            section not in SECTIONS
            or k["id"] != uid
            or len(q["prompt"]) != 1
            or q["prompt"][0]["role"] != "user"
            or hashlib.sha256(q["prompt"][0]["content"].encode()).hexdigest() != uid
        ):
            raise ValueError("Question and answer key disagree")
        if uid not in answers:
            raise ValueError(f"Missing response for {uid}. Use a null answer to abstain.")
        answer = answers.pop(uid)
        result = _choice(q, k, answer)
        results[section][q["task"]].append(result)
        counts[section] += 1
        invalid += int(not result["valid"])
        if section in PROGRAMS:
            if k["request_id"] in programs[section]:
                raise ValueError("Repeated operating request")
            programs[section][k["request_id"]] = (q, k, answer)
    if (
        answers
        or dict(counts) != doc["sections"]
        or not counts
        or counts.total() != doc["questions"]
    ):
        raise ValueError("Unexpected response IDs or incomplete exam")
    out = dict(
        exam_sha256=hashlib.sha256(raw).hexdigest(),
        responses_sha256=hashlib.sha256(response_text).hexdigest(),
        parent=doc["snapshot"],
        split=doc["split"],
        questions=counts.total(),
        invalid=invalid,
    )
    if "science" in results:
        detail = {k: _accuracy(v) for k, v in sorted(results["science"].items())}
        out["science"] = dict(
            macro_accuracy=mean(d["accuracy"] for d in detail.values()), tasks=detail
        )
    if "local_forces" in results:
        sites = results["local_forces"]["force_local"]
        out["local_forces"] = dict(
            **_accuracy(sites),
            alignment=mean(r["alignment"] for r in sites),
            downhill=mean(r["alignment"] > 0 for r in sites),
        )
    if "placement" in results:
        out["placement"] = {k: _placement(v) for k, v in sorted(results["placement"].items())}
        if "science" in results:
            terms = {k: (1 + v["utility"]) / 2 for k, v in out["placement"].items()}
            terms["science"] = out["science"]["macro_accuracy"]
            if terms.keys() != WEIGHTS.keys():
                raise ValueError("Missing placement task")
            out["composite"] = dict(
                weights=WEIGHTS,
                components=terms,
                score=sum(terms[k] * w for k, w in WEIGHTS.items()),
            )
    for section in programs:
        out[section] = _program(results[section]["assembly"], section)
    if len(programs) == 2:
        out["paired"] = _paired(programs)
    return out


def arguments(parser):
    parser.add_argument("exam", type=Path, help="Directory containing exam.json and the key")
    parser.add_argument("responses", type=Path, help="JSON Lines with id and answer on every line")
    parser.add_argument("--sha256", help="Expected SHA-256 of exam.json")
    parser.add_argument("--report", type=Path, help="New output path for the score breakdown")


def run(args):
    result = score(args.exam, args.responses, sha256=args.sha256)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.report:
        if args.report.resolve().is_relative_to(args.exam.resolve()):
            raise ValueError("Write the report outside the exam")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            print(text, file=f)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    try:
        run(p.parse_args())
    except (ValueError, OSError) as error:
        p.error(str(error))
