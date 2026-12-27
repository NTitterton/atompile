"""Count independent repair requests, shared training examples and repeated observations."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot

RELEASES = ("rivals", "repairs", "edit-credit", "repair-episodes")
BUILD = ("driver", "follower", "span", "axial", "clock")
CONDITIONS = ("start", "span", "axial", "diameter", "load", "pitch")


def rows(db, config, split, columns):
    for batch in db.batches(config, split, columns=columns.split()):
        yield from batch.to_pylist()


def obs(b, s, prompt):
    build = tuple(b[k] for k in BUILD)
    stress = tuple(s[k] for k in CONDITIONS)
    return dict(
        cuts=build[:2],
        build=build,
        installation=stress,
        duty=stress[-2:],
        case=(build, stress),
        prompt=prompt,
    )


def distinct(group):
    return {name: {e[name] for e in group if e[name] is not None} for name in group[0]}


def count(group, reference=()):
    items = distinct(group)
    out = dict(rows=len(group), distinct={k: len(v) for k, v in items.items()})
    if reference:
        known = distinct(reference)
        out["shared_distinct"] = {k: len(v & known[k]) for k, v in items.items()}
        out["rows_seen"] = {k: sum(e[k] in known[k] for e in group) for k in known}
    return out


def training(db):
    """Exclude the two shared rounds from the total. Check both relabelings."""
    groups = {}
    record = {}
    reused = {}
    for name, folder, split, text in (
        ("supervision", "rivals", "train", "input"),
        ("validation", "rivals", "validation", "input"),
        ("league", "repairs", "train", "prompt"),
        ("episodes", "repair-episodes", "train", "prompt"),
    ):
        group = {}
        fields = f"id parent installation {text}"
        if name == "episodes":
            fields += " shared_id"
        for row in rows(db[folder], "decisions", split, fields):
            key = row["id"]
            if key in record:
                raise ValueError("Repeated training ID")
            item = obs(row["parent"], row["installation"], row[text])
            record[key] = item
            prior = row.get("shared_id")
            if prior is not None:
                if prior in reused or groups["league"].get(prior) != item:
                    raise ValueError("Shared episode has changed")
                reused[prior] = key
            else:
                group[key] = item
        groups[name] = group
    if len(reused) != 24:
        raise ValueError("Expected two shared rounds")
    for label, source in (("supervision", "supervision"), ("preferences", "league")):
        seen = set()
        for row in rows(db["edit-credit"], label, "train", "id parent installation prompt"):
            key = row["id"]
            if key in seen or groups[source].get(key) != obs(
                row["parent"], row["installation"], row["prompt"]
            ):
                raise ValueError("Credit table is not a relabeling of the same inputs")
            seen.add(key)
        if seen != groups[source].keys():
            raise ValueError("Incomplete credit table")
    return {k: list(v.values()) for k, v in groups.items()}


def sessions(db):
    """Return two edits per game, with one common assignment for every policy at an index."""
    records = {}
    assignments = {}
    prompts = defaultdict(list)
    outcomes = defaultdict(Counter)
    for name in RELEASES[1:]:
        trials = {}
        for r in rows(db[name], "sessions", "test", "id policy index opening installation"):
            i, policy = r["index"], r["policy"]
            pair = r["opening"], r["installation"]
            if assignments.setdefault(i, pair) != pair or (policy, i) in records:
                raise ValueError("Inconsistent paired request or duplicate policy")
            records[policy, i] = r["id"]
            if r["id"] in trials:
                raise ValueError("Repeated session ID")
            trials[r["id"]] = r
        edits = defaultdict(dict)
        for e in rows(
            db[name], "edits", "test", "id policy candidate before after prompt retained code"
        ):
            key = e["id"]
            if (
                key not in trials
                or e["policy"] != trials[key]["policy"]
                or e["candidate"] in edits[key]
            ):
                raise ValueError("Duplicate or unmatched attempt")
            edits[key][e["candidate"]] = e
        for key, r in trials.items():
            if set(edits[key]) != {1, 2}:
                raise ValueError("Incomplete pair of edits")
            a, b = edits[key][1], edits[key][2]
            if a["before"] != r["opening"] or b["before"] != a["after"]:
                raise ValueError("Unlinked repair attempts")
            spec = r["policy"] + "." + ("first" if r["index"] < 96 else "second")
            prompts[spec].extend(obs(e["before"], r["installation"], e["prompt"]) for e in (a, b))
            repeat = a["prompt"] is not None and a["prompt"] == b["prompt"]
            outcomes[spec].update(
                sessions=1,
                repeated_prompt=int(repeat),
                repeat_changed_code=int(repeat and a["code"] != b["code"]),
                different_first_build=int(a["after"] != a["before"]),
                new_second_build=int(b["after"] not in (r["opening"], a["after"])),
                selected_first=int(a["retained"]),
                selected_second=int(b["retained"]),
            )
    if set(assignments) != set(range(192)) or any(v["sessions"] != 96 for v in outcomes.values()):
        raise ValueError("Incomplete sessions")
    return [obs(b, s, None) for b, s in assignments.values()], prompts, outcomes


def audit(db):
    training_sets = training(db)
    reserved, prompts, outcomes = sessions(db)
    valid = training_sets.pop("validation")
    train = sum(training_sets.values(), [])
    # Both the fitting and epoch selection sets influenced the published checkpoints.
    known = train + valid
    tests = [x for group in prompts.values() for x in group]
    return dict(
        manifests={k: db[k].sha256 for k in RELEASES},
        decisions={k: count(v) for k, v in training_sets.items()},
        combined=count(train),
        validation_vs_training=count(valid, train),
        requests_vs_training_and_validation=count(reserved, known),
        attempts_vs_training_and_validation=count(tests, known),
        strategies={k: dict(**outcomes[k], **count(prompts[k], known)) for k in sorted(prompts)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    p.add_argument("--index", type=Path, default=Path("reports/experiments.json"))
    p.add_argument("--report", type=Path, default=Path("reports/repair-coverage.json"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    pins = json.loads(args.index.read_bytes())["snapshots"]
    doc = audit({k: Snapshot(args.root / k, sha256=pins[k]["sha256"]) for k in RELEASES})
    if args.verify or args.report.exists():
        if json.loads(args.report.read_bytes()) != doc:
            raise ValueError("Coverage differs from saved report")
    else:
        atomic_json(args.report, doc)
    print(doc["combined"])
    print(doc["attempts_vs_training_and_validation"])


if __name__ == "__main__":
    main()
