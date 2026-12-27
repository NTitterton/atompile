"""Find identical successive GPT-OSS prompts and replay a per-session answer cache."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import game, program
from nanollm.workshop import assess, compare, head, reset_test, study

PANELS = ("same", "transfer")


def rows(db, table, policies):
    for block in db.batches(table, "test"):
        for r in block.to_pylist():
            if r["policy"] in policies:
                yield r


def mapping(source, field):
    out = {}
    for r in source:
        k = field(r)
        if k in out:
            raise ValueError("Duplicate comparison key")
        out[k] = r
    return out


def inspect_turns(request, pair):
    a, b = pair
    builds = [request["opening"], a["after"], b["after"]]
    grades = request["scores"]
    if (
        [a["before"], b["before"]] != builds[:2]
        or grades[1:] != [a["grade"], b["grade"]]
        or not np.isfinite(grades).all()
        or request["choice"] != int(np.argmax(grades))
        or request["selected"] != builds[request["choice"]]
    ):
        raise ValueError("Inconsistent request or chosen design")
    for i, turn in enumerate(pair, 1):
        probs = np.array(turn["probabilities"])
        move = program.Edit.parse(turn["code"])
        built = move.apply(game.Build(**turn["before"]))
        if (
            turn["policy"] != request["policy"]
            or built != game.Build(**turn["after"])
            or turn["changed"] != (turn["before"] != turn["after"])
            or turn["candidate"] != i
            or turn["retained"] != (request["choice"] == i)
            or probs.shape != (head.N_FIELDS, head.WORDS)
            or probs[~head.field_mask("cpu").numpy()].any()
            or not np.isfinite(probs).all()
            or np.min(probs) < 0
            or not np.allclose(probs.sum(1), 1, atol=1e-6, rtol=1e-6)
            or list(move.values) != probs.argmax(1).tolist()
        ):
            raise ValueError("Wrong edit, probabilities or selection")
    same = a["prompt"] == b["prompt"]
    if (
        same != (builds[0] == builds[1])
        or same
        and (a["input_tokens"] != b["input_tokens"] or grades[0] != grades[1])
    ):
        raise ValueError("Changed context or starting position")
    if not same:
        return None
    # With the first reply reused, all three candidates are the opening.
    # Probability comparisons stop at the first different greedy token.
    a_values, b_values = (program.Edit.parse(r["code"]).values for r in pair)
    field = next((j for j in range(head.N_FIELDS) if a_values[j] != b_values[j]), None)
    stop = head.N_FIELDS if field is None else field + 1
    x, y = (np.asarray(r["probabilities"][:stop]) for r in pair)
    return dict(
        id=request["id"],
        first=a["code"],
        second=b["code"],
        first_difference=None if field is None else program.FIELDS[field],
        max_probability_delta=float(np.max(np.abs(x - y))),
        different_build=b["changed"],
        different_selection=request["selected"] != builds[0],
    )


def repeated(group):
    """Use the actual slot order before grouping the first 35 blocks in pairs."""
    if len(group) % 2 or study.settings()["cache"]["batch"] != 2:
        raise ValueError("Expected two inputs per frozen microbatch")
    # Same alignment as generate.context, including space for every continuation.
    widths = []
    for j in (0, 1):
        tokens = max(pair[j]["input_tokens"] for _, pair in group)
        widths.append((tokens + head.N_FIELDS - 1 + 15) // 16 * 16)
    out = {}
    for k, (case, pair) in enumerate(group):
        record = inspect_turns(case, pair)
        if record is None:
            continue
        other, neighbor = group[k ^ 1]
        out[case["id"]] = dict(
            **record,
            widths=widths,
            neighbor=other["id"],
            neighbor_changed=neighbor[0]["prompt"] != neighbor[1]["prompt"],
        )
    return out


def breakdown(records):
    records = list(records)
    return dict(
        repeated=len(records),
        changed_probabilities=sum(r["max_probability_delta"] > 0 for r in records),
        max_probability_delta=max((r["max_probability_delta"] for r in records), default=0.0),
        changed_codes=sum(r["first_difference"] is not None for r in records),
        changed_builds=sum(r["different_build"] for r in records),
        changed_selections=sum(r["different_selection"] for r in records),
        first_changed_field=dict(
            Counter(r["first_difference"] for r in records if r["first_difference"])
        ),
    )


def scores(items):
    return dict(
        passes=sum(r["passed"] for r in items),
        complete=sum(r["passed"] == 4 for r in items),
        grade=float(np.mean([r["grade"] for r in items])),
    )


def comparison(indices, policies, requests, panel, changed):
    """Use measured openings on the same installation for every recalled hold."""
    take = compare.resample()
    source = []
    for name in ("original", "reuse"):
        outcomes = {}
        for policy in policies:
            results = []
            for i in indices:
                case = requests[i, policy]
                fixed, initial = panel[i, policy], panel[i, "opening"]
                if (
                    case["selected"] != fixed["build"]
                    or case["opening"] != initial["build"]
                    or fixed["installation"] != initial["installation"]
                    or fixed["build"] == initial["build"]
                    and (fixed["grade"], fixed["passed"]) != (initial["grade"], initial["passed"])
                ):
                    raise ValueError("Missing or mismatched paired measurements")
                results.append(initial if name == "reuse" and case["id"] in changed else fixed)
            outcomes[policy] = results
        source.append(outcomes)
    original, reuse = source

    def contrast(a, b):
        return compare.paired([r["grade"] for r in a], [r["grade"] for r in b], take)

    pairs = [("league", "sft"), ("sft", policies[0])]
    if "reset" in policies:
        pairs = [("reset", "league"), ("league", "sft")]
    return dict(
        by_policy={
            k: dict(
                original=scores(original[k]),
                reuse=scores(reuse[k]),
                difference=contrast(reuse[k], original[k]),
            )
            for k in policies
        },
        paired={
            a + "-" + b: dict(
                original=contrast(original[a], original[b]), reuse=contrast(reuse[a], reuse[b])
            )
            for a, b in pairs
        },
    )


def measure(db, reset):
    policies = tuple(reset_test.SLOTS.values()) if reset else assess.names()
    indices = reset_test.sessions() if reset else range(assess.cfg()["sessions"])
    n = len(indices) * len(policies)
    requests = mapping(rows(db, "sessions", policies), lambda r: (r["index"], r["policy"]))
    edits = mapping(rows(db, "edits", policies), lambda r: (r["id"], r["candidate"]))
    if len(requests) != n or len(edits) != 2 * n:
        raise ValueError("Missing repair sessions or proposals")
    records = {}
    seen = set()
    duplicate = Counter()
    for batch in reset_test.batches() if reset else assess.batches():
        group = []
        for i in batch:
            for player in policies:
                case = requests[i, player]
                key = f"repair.{i:03}.{player}"
                if case["id"] != key or key in seen:
                    raise ValueError("Wrong comparison slots")
                seen.add(key)
                pair = [edits[key, 1], edits[key, 2]]
                duplicate[player] += int(pair[1]["after"] in (case["opening"], pair[0]["after"]))
                group.append((case, pair))
        records.update(repeated(group))
    changed = {r["id"] for r in records.values() if r["different_selection"]}
    panels = {}
    for label in PANELS:
        group = mapping(
            (
                r
                for r in rows(db, "deployed", (*policies, "opening"))
                if r["index"] in indices and r["panel"] == label
            ),
            lambda r: (r["index"], r["policy"]),
        )
        panels[label] = comparison(indices, policies, requests, group, changed)
    return dict(
        study=db.sha256,
        script=digest(Path(__file__)),
        sessions=n,
        duplicate_second=dict(duplicate),
        by_policy={
            p: breakdown(r for r in records.values() if r["id"].endswith("." + p)) for p in policies
        },
        by_batch={
            key: breakdown(
                r
                for r in records.values()
                if (r["widths"][0] != r["widths"][1]) == width and r["neighbor_changed"] == other
            )
            for key, width, other in (
                ("neither", False, False),
                ("neighbor", False, True),
                ("width", True, False),
                ("both", True, True),
            )
        },
        repeated=breakdown(records.values()),
        panels=panels,
        details=list(records.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reset", action="store_true")
    p.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    name = "repair-episodes" if args.reset else "repairs"
    pin = json.loads(Path("reports/experiments.json").read_bytes())["snapshots"][name]["sha256"]
    db = Snapshot(args.root / name, sha256=pin)
    result = measure(db, args.reset)
    path = Path("reports") / (name + "-repeated.json")
    if args.verify or path.exists():
        compare_lock(json.loads(path.read_bytes()), result)
    else:
        atomic_json(path, result)
    print(result["repeated"])
    print(result["panels"]["transfer"]["by_policy"]["league"]["reuse"])


if __name__ == "__main__":
    main()
