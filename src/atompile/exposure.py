"""Compare visible training messages and quantify how much sampling repeats a duel."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint

from . import preferences, sft
from .fetch import atomic_json


def prompt_key(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def program_key(text, family):
    """Group the same request before and after adding the explicit drive and legal menu."""
    if family not in sft.PROGRAMS:
        return prompt_key(text), ()
    before, separator, codes = text.rpartition("\nChoose one complete program from this list.\n")
    body, _, description = before.rpartition("\n")
    expected = (
        "The speed above is a target."
        if family == "powered"
        else "The driver maintains the requested speed"
    )
    menu = tuple(codes.splitlines())
    if (
        not body
        or not separator
        or not description.startswith(expected)
        or len(set(menu)) != 16
        or len(menu) != 16
        or any(len(p.split()) != 5 for p in menu)
    ):
        raise ValueError("Wrong motor description or program menu")
    return prompt_key(body), menu


def batches(parent, family, schema, columns=None):
    for path in parent.inputs(family):
        table = pq.ParquetFile(path)
        if table.schema_arrow != schema:
            raise ValueError("Unexpected conversation format")
        yield from table.iter_batches(batch_size=2048, columns=columns)


def repeated_weights(keys):
    """Return relative loss weights with total one per request and equal mass per pair."""
    count = Counter(keys)
    unique = Counter(request for request, _ in count)
    return {key: 1 / (unique[key[0]] * n) for key, n in count.items()}


def preference_weights(folder, family, *, sha256=None):
    """Index an exported strict preference by (request_id, pair_id), without reading text."""
    if family not in preferences.SETS:
        raise ValueError("Unknown league")
    parent = sft.Parent(Path(folder), sha256)

    def pairs():
        for batch in batches(parent, family, preferences.SCHEMA, ["request_id", "pair_id"]):
            yield from zip(batch[0].to_pylist(), batch[1].to_pylist(), strict=True)

    return repeated_weights(pairs())


def content(batch, field, role):
    column = batch.column(field)
    if column.null_count or any(n != 1 for n in column.value_lengths().to_pylist()):
        raise ValueError("Expected one message")
    msg = column.flatten()
    if set(msg.field("role").to_pylist()) != {role}:
        raise ValueError("Different message role")
    return msg.field("content").to_pylist()


def supervision(parent):
    visible = {}
    overlap = Counter()
    contradictory = Counter()
    assembly = {}
    menus = {}
    labels = {}
    for family in sft.SETS:
        if family not in parent.counts:
            continue
        for batch in batches(parent, family, sft.SCHEMA, ["task", "prompt", "completion"]):
            prompts = content(batch, "prompt", "user")
            answers = content(batch, "completion", "assistant")
            for task, text, value in zip(batch["task"].to_pylist(), prompts, answers, strict=True):
                key = prompt_key(text)
                if key in visible:
                    overlap[family] += 1
                    if visible[key] != value:
                        contradictory[family] += 1
                visible.setdefault(key, value)
                if task != "assembly":
                    continue
                base, menu = program_key(text, family)
                if family == "machines":
                    assembly[base] = value
                elif (
                    value not in menu
                    or menus.setdefault(base, menu) != menu
                    or (base, family) in labels
                ):
                    raise ValueError("Invalid repeated training window")
                else:
                    labels[base, family] = value
    if set(menus) - set(assembly) and "machines" in parent.counts:
        raise ValueError("New window outside the assembly curriculum")
    changed = None
    if all(k in parent.counts for k in sft.PROGRAMS):
        if len(labels) != 2 * len(menus):
            raise ValueError("Unpaired training windows")
        changed = sum(labels[q, "library"] != labels[q, "powered"] for q in menus)
    stats = dict(
        rows=sum(counts["train"] for counts in parent.counts.values()),
        unique_messages=len(visible),
        repeated_messages=sum(overlap.values()),
        conflicting_repeats=sum(contradictory.values()),
        assembly_requests=len(assembly),
        menu_requests=len(menus),
        different_teachers=changed,
    )
    return visible, assembly | menus, stats


def comparisons(parent, family, visible, sft_requests, *, panels=None):
    counts = Counter()
    selected = defaultdict(set)
    requests = {}
    collisions = set()
    repeated = set()
    ids = set()
    for batch in batches(parent, family, preferences.SCHEMA):
        for row in batch.to_pylist():
            req = row["request_id"]
            text = row["prompt"][0]["content"]
            if prompt_key(text) in visible:
                collisions.add(req)
            chosen = row["chosen"][0]["content"]
            rejected = row["rejected"][0]["content"]
            if req not in requests:
                base, menu = program_key(text, family)
                requests[req] = (text, base, menu)
                if base in sft_requests:
                    repeated.add(req)
            original, _, menu = requests[req]
            pair = tuple(sorted((chosen, rejected)))
            identity = fingerprint([family, req, row["epoch"], row["duel"]])
            if (
                identity in ids
                or original != text
                or identity != row["id"]
                or chosen == rejected
                or menu
                and (chosen not in menu or rejected not in menu)
                or row["pair_id"] != fingerprint([family, req, *[s.split() for s in pair]])
            ):
                raise ValueError("Duplicated encounter, mismatched prompt or ambiguous identity")
            if panels is not None:
                n = row["challenges"]
                a, b = row["chosen_passes"], row["rejected_passes"]
                if n != {"library": 3, "powered": 2}[family] or not (0 <= a <= n and 0 <= b <= n):
                    raise ValueError("Different panel size or invalid number of passes")
                # Repeated duels share the same measurements in these two leagues.
                # Store the first physical row for each observed outcome.
                panels.setdefault((req, pair), {}).setdefault((chosen, a, b), len(ids))
            ids.add(identity)
            counts[req, pair] += 1
            selected[req, pair].add(chosen)
    n = sum(counts.values())
    stats = dict(
        strict_rows=n,
        requests_with_strict_pairs=len(requests),
        unique_pairs=len(counts),
        repeated_rows=n - len(counts),
        largest_repeat=max(counts.values()),
        contradictory_pairs=sum(len(winners) > 1 for winners in selected.values()),
        exact_sft_prompts=len(collisions),
        sft_requests_before_menu=len(repeated),
        pair_frequency={str(k): v for k, v in sorted(Counter(counts.values()).items())},
    )
    return stats, requests, selected


def agreement(left, right):
    common = set(left) & set(right)
    comparable = [k for k in common if len(left[k]) == len(right[k]) == 1]
    return dict(
        shared=len(common),
        unambiguous=len(comparable),
        reversed=sum(left[k] != right[k] for k in comparable),
        requests=len({req for req, _ in comparable}),
    )


def motor_switches(library, powered):
    """Find matched duels where only the winner passed every trial on each drive."""
    pairs = []
    eligible = 0
    for key, torque in powered.items():
        fixed = library.get(key, {})
        if len(fixed) != 1 or len(torque) != 1:
            continue
        (a, passed_a, other_a), i = next(iter(fixed.items()))
        (b, passed_b, other_b), j = next(iter(torque.items()))
        if passed_a == 3 and other_a < 3 and passed_b == 2 and other_b < 2:
            eligible += 1
            if a != b:
                pairs.append(dict(request_id=key[0], library_row=i, powered_row=j))
    return dict(
        eligible_pairs=eligible,
        different_winners=len(pairs),
        requests_with_switches=len({p["request_id"] for p in pairs}),
        pairs=sorted(pairs, key=lambda p: p["powered_row"]),
    )


def assess(supervised, compare):
    def edition(parent, kind):
        record = json.loads(parent.path("provenance/edition.json").read_bytes())
        if record["version"] != "atompile-" + kind + "-v1":
            raise ValueError("Wrong edition")
        return record

    a = edition(supervised, "sft")
    b = edition(compare, "preferences")
    if a["parent"] != b["parent"]:
        raise ValueError("The training editions were built from different parent snapshots")
    visible, requests, stats = supervision(supervised)
    leagues = {}
    observed = {}
    questions = {}
    menus = {}
    panels = {family: {} for family in sft.PROGRAMS}
    for family in compare.counts:
        summary, entries, selected = comparisons(
            compare, family, visible, requests, panels=panels.get(family)
        )
        for key, (_, q, m) in entries.items():
            if questions.setdefault(key, q) != q or m and menus.setdefault(key, m) != m:
                raise ValueError("Changed underlying operating request")
        expected = b["leagues"][family]
        if (
            summary["strict_rows"] != expected["rows"]
            or summary["unique_pairs"] != expected["unique_pairs"]
            or summary["contradictory_pairs"] != expected["contradictions"]
        ):
            raise ValueError("Pair grouping disagrees with builder receipt")
        leagues[family] = summary
        observed[family] = selected
    paired = None
    switches = None
    if all(k in observed for k in sft.PROGRAMS):
        paired = agreement(observed["library"], observed["powered"])
        switches = motor_switches(**panels)
    return dict(
        parent=a["parent"],
        sft=supervised.sha256,
        preferences=compare.sha256,
        supervision=stats,
        leagues=leagues,
        distinct_preference_requests=len(questions),
        common_menu_pairs=paired,
        motor_switches=switches,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sft", type=Path)
    p.add_argument("preferences", type=Path)
    p.add_argument("--sft-sha256")
    p.add_argument("--preferences-sha256")
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    for root in [args.sft, args.preferences]:
        if args.report.resolve().is_relative_to(root.resolve()):
            p.error("Keep the report outside the input editions")
    result = assess(
        sft.Parent(args.sft, args.sft_sha256), sft.Parent(args.preferences, args.preferences_sha256)
    )
    atomic_json(args.report, result)
    print(result["supervision"])
    print(result["common_menu_pairs"])


if __name__ == "__main__":
    main()
