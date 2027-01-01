"""Regrade saved direct answers with each original task's own scorer and counting unit."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import direct_players as archive
from .fetch import digest

d = archive.d
TASK = "inspect-design"
SCORE = Path("reports/direct-events.json")


def binomial(gained, lost):
    """Exact two-sided conditional test of a fair sign on discordant pairs."""
    if any(type(x) is not int or x < 0 for x in (gained, lost)) or gained + lost > 2048:
        raise ValueError("Expected paired launch drafts")
    n = gained + lost
    if not n:
        return 1.0
    term = total = 1
    for i in range(1, min(gained, lost) + 1):
        term = term * (n - i + 1) // i
        total += term
    return min(1.0, total / (1 << (n - 1)))


def wins(panel, moves):
    """Check for strict expansion of the set of original passes, one bit per start."""
    results = []
    for (old, after), action in zip(panel, moves, strict=True):
        if action is None:
            results.append(False)
            continue
        if type(action) is not int or not 0 <= action < 48 or len(after) != 48:
            raise ValueError("Expected one legal move or a missing response")
        new = after[action]
        results.append(old != new and old | new == new)
    return results


def paired(panel, reference, challenger):
    x = wins(panel, reference)
    y = wins(panel, challenger)
    common = sum(a and b for a, b in zip(x, y, strict=True))
    gained, lost = sum(y) - common, sum(x) - common
    return dict(
        drafts=len(x),
        common=common,
        neither=len(x) - gained - lost - common,
        gained=gained,
        lost=lost,
        net=gained - lost,
        moved=sum(a != b for a, b in zip(reference, challenger, strict=True)),
        two_sided=binomial(gained, lost),
    )


def frequency(values):
    counts = Counter()
    for v in values:
        if type(v) is int:
            counts[v] += 1
    if not counts:
        return dict(choices=0, mode=None, uses=0)
    number = min(counts, key=lambda i: (-counts[i], i))
    return dict(choices=len(counts), mode=number, uses=counts[number])


def theme(events, event, lib, rows):
    """Load official outcomes once per task. Always score with its pinned grader."""
    if not events["ready"](event, lib):
        raise ValueError("This event has no public outcome yet")
    score = lib["score"]
    role = event.role
    if event.script == "preserve_play":
        starts = lib["observations"]()
        answers = lib["answer_key"](starts)

        def preserve(raw):
            return score(starts, answers, raw, questions=rows)

        return preserve, [(row[2], y) for row, y in zip(starts, answers, strict=True)]
    cases = lib["inputs"]()
    if event.script == "inspect_launches":
        answers = lib["answers"](cases)
        return (lambda raw: score(role, cases, answers, raw)), (
            [(row[1], y) for row, y in zip(cases, answers, strict=True)]
            if role == "designer"
            else None
        )
    if event.script == "predict_signs":
        target, players, _ = lib["answers"](cases[1])
        opponent = players["forecaster"]["league"] if role == "inspector" else None
        return (lambda raw: score(role, raw, target, opponent)), None
    if event.script == "restore_support":
        target = lib["truth"](cases, lib["read"]("paired-supports"))
        return (lambda raw: score(role, raw, cases, target)), None
    if event.script != "torque_bids":
        raise ValueError("Unknown scorer")
    target = lib["truth"](lib["read"]("tested-torque"))
    return (lambda raw: score(role, raw, target)), None


def strict(grades):
    return grades["score"]["wins"] if "score" in grades else grades["strict"]


def evaluate(event, rows, panel, scorer, responses):
    results = {}
    moves = {}
    for model, payload in responses.items():
        grades = scorer(payload)
        check = grades.get("score", grades)
        if check["invalid"] or grades.get("issues"):
            raise ValueError("Invalid recorded submission " + model)
        extra = {}
        if panel is not None:
            choice, errors = d.e.transfer.decode(payload, rows, 48)
            if errors or len(choice) != len(panel) or strict(grades) != sum(wins(panel, choice)):
                raise ValueError("Strict win audit failed")
            extra["edits"] = frequency(choice)
            moves[model] = choice
        results[model] = dict(sha256=d.e.files.digest(payload), grade=grades, **extra)
    comparisons = {}
    if moves:
        for reference in ("gpt-oss/base", "gpt-oss/supervised", "gpt-oss/fixed"):
            if reference not in moves:
                continue
            comparisons[reference] = {
                name: paired(panel, moves[reference], vote)
                for name, vote in moves.items()
                if name != reference
            }
    return dict(prompts=len(rows), field=event.field, players=results, paired=comparisons)


def series(split, rows, saved):
    """Produce JSON Lines, checking the original submission hash for every player."""
    out = {}
    for model, (record, cfg, table) in saved.items():
        answers, masked = archive.join(cfg, split, model, rows, table, archive.prompt(model))
        hashes = {key: d.e.files.digest(raw) for key, raw in answers.items()}
        note = record["submissions"]
        if hashes != note["answers"][split] or masked != note["masked"].get(split, {}):
            raise ValueError("Different answer or legality mask")
        for key, payload in answers.items():
            out[f"{model}/{key}"] = payload
    return out


def score(events, pins):
    if set(pins) - set(d.MODELS) or not pins:
        raise ValueError("Select a published checkpoint")
    saved = {k: archive.open_record(k, v) for k, v in pins.items()}
    scope = {}
    for split, packet in d.e.EVENTS.items():
        name = packet.event
        e, lib, rows, _ = events["packet"](name)
        answers = series(split, rows, saved)
        scorer, panel = theme(events, e, lib, rows)
        item = evaluate(e, rows, panel, scorer, answers)
        if (
            events["score"](e, lib, next(iter(answers.values())))
            != next(iter(item["players"].values()))["grade"]
        ):
            raise ValueError("Public event runner and cached grader disagree")
        f = events["HOME"] / (e.script + ".py")
        scope[name] = dict(module=digest(f), **item)
    primary = None
    if "gpt-oss" in saved:
        primary = scope[TASK]["paired"]["gpt-oss/base"]["gpt-oss/league"]
    return dict(
        version="direct-grades-1",
        protocol=d.PIN,
        predictions=pins,
        runner=digest(events["HOME"] / "events.py"),
        method=digest(Path(__file__)),
        events=scope,
        primary=primary,
    )


def compare(events, folder, model, sha256, player):
    """Keep all invalid external responses in the official denominator."""
    run = events["inspect"](folder, grade=True)
    name = run["run"]["questions"]["event"]
    event, lib, rows, _ = events["packet"](name)
    record = archive.open_record(model, sha256)
    answers = series(name.replace("-", "_"), rows, {model: record})
    tag = f"{model}/{player}"
    if tag not in answers:
        raise ValueError("Unknown direct model")
    score, panel = theme(events, event, lib, rows)
    baseline = score(answers[tag])
    supplied = d.e.files.response(Path(folder) / "answers.jsonl")
    if score(supplied) != run["result"]:
        raise ValueError("Different scored submission")
    out = dict(
        event=name,
        reference=tag,
        baseline=baseline,
        submitted=run["result"],
        reference_digest=d.e.files.digest(answers[tag]),
        submission_digest=d.e.files.digest(supplied),
    )
    if panel is not None:
        original = d.e.transfer.decode(answers[tag], rows, 48)[0]
        proposed = d.e.transfer.decode(supplied, rows, 48)[0]
        out["paired"] = paired(panel, original, proposed)
        if out["paired"]["net"] != strict(run["result"]) - strict(baseline):
            raise ValueError("Inconsistent submitted comparison")
    return out
