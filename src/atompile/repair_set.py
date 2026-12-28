"""Extract measured, train-only repairs and within-installation preferences."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .atlas import referenced
from .fetch import atomic_json, digest
from .snapshot import Snapshot


def rows(snapshot, name):
    by_id = {}
    for batch in snapshot.batches(name, "train"):
        for item in batch.to_pylist():
            key = item["id"]
            if key in by_id:
                raise ValueError(f"Repeated {name} identity")
            by_id[key] = item
    return by_id


def command(d, action, layout, design):
    b = d["parent"]
    if not re.fullmatch(r"[0-9]{18}", action):
        raise ValueError("Expected six complete numbers")
    numbers = [int(action[i : i + 3]) for i in range(0, 18, 3)]
    if numbers[0] != d["diagnosis"] or any(
        v not in legal for v, legal in zip(numbers, layout["axes"], strict=True)
    ):
        raise ValueError("Wrong diagnosis or invalid edit")

    def shifted(name, index):
        lo, hi = design[name]
        return round(min(hi, max(lo, b[name] + design[name + "_steps"][index])), 6)

    _, a, c, s, x, k = numbers
    return dict(
        driver=a,
        follower=c,
        span=shifted("span", s),
        axial=shifted("axial", x),
        clock=(b["clock"] + k) % design["clock"],
    )


def grade(v):
    if type(v) not in (int, float) or not 0 <= v <= 1:
        raise ValueError("Expected measured work fractions between zero and one")
    return v


def pairs(decisions, targets, layout, config):
    """Pool literal commands only when the unrounded installation, parent and readings agree."""
    if layout["format"] != "rivals-data-v1" or layout["fields"] != [
        "fault",
        "driver",
        "follower",
        "span",
        "axial",
        "clock",
    ]:
        raise ValueError("Expected Rivals decisions")
    cfg = config["training"]
    seeds = cfg["seeds"][:-1]
    design = config["design"]
    if (
        {str(k) for k in seeds} != {k for k, v in layout["split"].items() if v == "train"}
        or not seeds
        or cfg["seeds"][-1] in seeds
        or any(design[k + "_steps"][0] != 0 for k in ("span", "axial"))
    ):
        raise ValueError("Unexpected training split or hold command")
    expected = {
        f"{seed}.{arm}.{i:03}.{lane}"
        for seed in seeds
        for arm in cfg["arms"]
        for i in range(cfg["rounds"])
        for lane in range(len(design["start"]))
    }
    if decisions.keys() != expected or targets.keys() != expected:
        raise ValueError("Missing, extra or held-out rows")
    records = defaultdict(list)
    for key in sorted(expected):
        d, t = decisions[key], targets[key]
        prompt = d["input"]
        if (
            key != f"{d['seed']}.{d['arm']}.{d['step']:03}.{d['lane']}"
            or d["seed"] not in seeds
            or d["choice"] != t["candidate"]
            or not isinstance(prompt, str)
            or not prompt.strip()
            or d["output"] != t["command"]
            or command(d, d["output"], layout, design) != t["commanded"]
        ):
            raise ValueError(f"Different decision or measured command at {key}")
        records[prompt].append(key)

    for prompt, ids in records.items():
        d = decisions[ids[0]]
        parent = d["parent"]
        before = grade(targets[ids[0]]["parent_score"])
        hold = f"{d['diagnosis']:03}{parent['driver']:03}{parent['follower']:03}000000000"
        if command(d, hold, layout, design) != parent:
            raise ValueError("Hold changed the original geometry")
        scores = {hold: before}
        for key in ids:
            q, t = decisions[key], targets[key]
            if (
                parent != q["parent"]
                or d["installation"] != q["installation"]
                or d["diagnosis"] != q["diagnosis"]
                or grade(t["parent_score"]) != before
            ):
                raise ValueError("Equal prompt text has inconsistent physical context")
            code, score = t["command"], grade(t["score"])
            if scores.setdefault(code, score) != score or (
                t["commanded"] == parent and score != before
            ):
                raise ValueError("Contradictory scores for the same repair")
        yield prompt, ranked(prompt, ids, hold, scores)


def ranked(prompt, ids, hold, scores):
    # Prefer the hold on either side of a tie, then the lexicographically first edit.
    return dict(
        id=hashlib.sha256(prompt.encode()).hexdigest(),
        decisions=ids,
        hold=hold,
        scores=scores,
        best=min(scores, key=lambda a: (-scores[a], a != hold, a)),
        worst=min(scores, key=lambda a: (scores[a], a != hold, a)),
    )


def write(folder, examples, minimum):
    stats = Counter()

    def message(role, text):
        return [dict(role=role, content=text)]

    def line(f, **kw):
        f.write(json.dumps(kw, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n")

    names = ["supervised.jsonl", "preferences.jsonl", "measurements.jsonl"]
    with (
        (folder / names[0]).open("x", encoding="utf8") as sft,
        (folder / names[1]).open("x", encoding="utf8") as preference,
        (folder / names[2]).open("x", encoding="utf8") as audit,
    ):
        for prompt, record in sorted(examples, key=lambda item: item[1]["id"]):
            scores = record["scores"]
            best, worst, hold = record["best"], record["worst"], record["hold"]
            bounds = record.get("score_ranges")
            # With measurements on multiple hosts, require separation even for
            # the least favorable observed combination. Single scores are exact.
            if bounds is None:
                left = scores[best] - scores[hold] > minimum
                both = scores[best] - scores[worst] > minimum
            else:
                left = bounds[best][0] - bounds[hold][1] > minimum
                both = bounds[best][0] - bounds[worst][1] > minimum
            question = dict(id=record["id"], prompt=message("user", prompt))
            if left:
                line(sft, **question, completion=message("assistant", best))
            if both:
                line(
                    preference,
                    **question,
                    chosen=message("assistant", best),
                    rejected=message("assistant", worst),
                )
            line(audit, **record, supervised=left, preference=both)
            stats.update(
                prompts=1,
                decisions=len(record["decisions"]),
                supervised=int(left),
                preferences=int(both),
                hold_preferred=int(both and hold == best),
                hold_rejected=int(both and hold == worst),
            )
    return dict(counts=dict(stats), files={name: digest(folder / name) for name in names})


def provenance(db, name):
    return referenced(db.root, db.files, "provenance/" + name)


def rivals(db):
    layout = json.loads(provenance(db, "layout.json").read_bytes())
    if layout["game"] != digest(provenance(db, "rivals.json")):
        raise ValueError("Different game settings")
    config = json.loads(provenance(db, "rivals.json").read_bytes())
    return rows(db, "decisions"), rows(db, "targets"), layout, config


def check_destination(dest, minimum, *sources):
    if type(minimum) not in (int, float) or not math.isfinite(minimum) or not 0 <= minimum <= 1:
        raise ValueError("Expected a minimum score difference between zero and one")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if any(dest.resolve().is_relative_to(db.root) for db in sources):
        raise ValueError("Write outside the snapshot")


def publish(
    db,
    dest,
    examples,
    minimum,
    *,
    source,
    include_layout=True,
    score="Mean of average and minimum credited work over four starts at 20 fs, without jitter.",
    **metadata,
):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "training"
        folder.mkdir()
        totals = write(folder, examples, minimum)
        definitions = ("rivals.json", "catalog.json", "Diamond_Machine_Parts.LICENSE")
        if include_layout:
            definitions = ("layout.json", *definitions)
        for name in definitions:
            shutil.copyfile(provenance(db, name), folder / name)
        info = dict(
            **metadata,
            split="train",
            score=score,
            minimum_exclusive=minimum,
            license="CC BY 4.0 for new data. See Diamond_Machine_Parts.LICENSE.",
            source=source,
            **totals,
        )
        atomic_json(folder / "selection.json", info)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)
    return info


def build(source, dest, *, sha256, minimum=0.0):
    """Read only the Rivals train decisions, train targets and provenance."""
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Supply the Rivals manifest SHA-256")
    db = Snapshot(source, sha256=sha256)
    dest = Path(dest)
    check_destination(dest, minimum, db)
    return publish(
        db,
        dest,
        pairs(*rivals(db)),
        minimum,
        version="atompile-repair-training-v1",
        parent=db.sha256,
        source="https://huggingface.co/datasets/nicktitterton/atompile/tree/rivals",
    )
