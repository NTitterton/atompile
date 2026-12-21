"""Check group balance, answer provenance, supervised rows and exclusion boundaries."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from check_release import verify_files
from matched_physics import example, rows

from atompile import science_rules as rules
from atompile import tasks
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint

ROOT = Path(__file__).resolve().parents[1]
WIDTH = {"population": 2, "species": 4, "force": 6}


def read(path):
    return json.loads(path.read_bytes())


def blind(q):
    """Redact only the displayed floats. Keep every other character of the message."""
    lines = q.prompt.splitlines()
    if q.task == "population":
        left, right = lines[-2][2:].split("  B ")
        if left.split()[0] != right.split()[0] or any(
            " near " not in part or len(part.split()) < 4 for part in (left, right)
        ):
            raise ValueError("Unpaired central elements")
        lines[-2] = re.sub(r"\d+\.\d{2}(?!\d)", "#", lines[-2])
    else:
        for j in range(2, len(lines) - 2):
            lines[j], n = re.subn(r"-?\d+\.\d{3}(?!\d)", "#", lines[j])
            if n != 3:
                raise ValueError("Expected three displayed coordinates")
        if q.task == "force":
            first = list(map(float, q.prompt.splitlines()[2].split()[1:]))
            axis = max(range(3), key=lambda i: abs(first[i]))
            if sum(abs(x) == abs(first[axis]) for x in first) != 1:
                raise ValueError("Ambiguous nearest neighbor axis")
            lines.append("xyz"[axis] + ("+" if first[axis] > 0 else "-"))
    return (q.source, "\n".join(lines))


def block(group):
    entries, predictions = zip(*group, strict=True)
    q = entries[0]
    if (
        sorted(x.answer for x in entries) != list("ABCDEF"[: WIDTH[q.task]])
        or len(set(predictions)) != 1
        or len({blind(x) for x in entries}) != 1
        or len({x.id for x in entries}) != len(entries)
        or any(x.task != q.task or x.split != q.split or x.actions != q.actions for x in entries)
    ):
        raise ValueError("Unequal questions or incomplete block")
    return q.task


def protected(parent):
    seen = set()
    addresses = set()
    masks = set()
    for name in ("science_examples", "force_cartesian", "force_local"):
        for split in parent.counts[name]:
            for b in parent.batches(
                name,
                split,
                columns=["id", "source", "object", "source_rows", "task", "prompt"],
                batch_size=512,
            ):
                for r in b.to_pylist():
                    seen.add(r["id"])
                    addresses.update((r["source"], r["object"], n) for n in r["source_rows"])
                    if r["task"] == "species":
                        masks.add(tasks.fingerprint(r["prompt"].rsplit("\n", 2)[0]))
    return seen, addresses, masks


def eligible_origins(parent, split, asked, masks):
    """Verify selected rows and count every use of the same masked body in the entire pool."""
    ani = {
        r["id"]: r for r in rows(parent, "ani_force_labels", split) if r["collection"] == "tasks"
    }
    first = 0
    wanted = sorted(asked, reverse=True)
    for b in parent.batches("tasks_aligned", split, batch_size=8192):
        for task, text in zip(b["task"].to_pylist(), b["prompt"].to_pylist(), strict=True):
            if task == "species":
                body = tasks.fingerprint(text.rsplit("\n", 2)[0])
                if body in masks:
                    masks[body] += 1
        end = first + len(b)
        while wanted and wanted[-1] < end:
            index = wanted.pop()
            if index < first:
                raise ValueError("Bad parent offset")
            r = tasks.Example.read(b.slice(index - first, 1).to_pylist()[0])
            k, q = asked[index]
            if (
                r.id != k["parent_id"]
                or r.task != q.task
                or r.group != q.group
                or r.split != split
                or (r.source, r.object, r.source_rows) != (q.source, q.object, q.source_rows)
                or r.details != q.details
                or r.actions != q.actions
            ):
                raise ValueError("Changed parent")
            if r.task == "species":
                left, _, a = rules.parts(q.prompt)
                right, _, bmenu = rules.parts(r.prompt)
                if (
                    left != right
                    or a[q.actions.index(q.answer)] != bmenu[r.actions.index(r.answer)]
                ):
                    raise ValueError("Answer changed while matching menus")
            elif q != r:
                raise ValueError("Changed original force or charge question")
            ref = ani.get(q.id)
            if (
                k["referenced"] != (ref is not None)
                or k["corrected"] != bool(ref and ref["different_answer"])
                or (ref and (not ref["eligible"] or q.answer != ref["reference_answer"]))
            ):
                raise ValueError("Changed force correction")
        first = end
    if wanted:
        raise ValueError("Missing parent prompts")


def verify(package, parent=None):
    verify_files(package.root, package.sha256)
    plan = read(package.root / "provenance/selection.json")
    if (
        plan["config"] != read(ROOT / "configs/matched.json")
        or set(package.counts) != {"matched_questions", "matched_keys", "supervised"}
        or set(package.counts["supervised"]) != {"train"}
    ):
        raise ValueError("Changed selection or table list")
    if parent:
        if parent.sha256 != plan["config"]["parent"]:
            raise ValueError("Different parent")
        holdouts, addresses, hidden = protected(parent)
        if (len(holdouts), len(addresses), len(hidden)) != tuple(
            plan["uniqueness"][k] for k in ("reserved_questions", "reserved_rows", "reserved_masks")
        ):
            raise ValueError("Incomplete exclusion set")
    frequencies = read(ROOT / "reports/science-priors.json")["counts"]
    stats = {}
    observed = set()
    source_rows = set()
    selected_masks = set()
    counts = (
        {
            tasks.fingerprint(r["prompt"][0]["content"].rsplit("\n", 2)[0]): 0
            for split in tasks.SPLITS
            for r in rows(package, "matched_questions", split)
            if r["task"] == "species"
        }
        if parent
        else {}
    )
    seen_blocks = set()
    for split in tasks.SPLITS:
        asked = {}
        groups = defaultdict(list)
        compositions = set()
        sources = defaultdict(Counter)
        answers = defaultdict(Counter)
        baseline = Counter()
        prior = None
        streams = [rows(package, k, split) for k in ("matched_questions", "matched_keys")]
        if split == "train":
            streams.append(rows(package, "supervised", split))
        for p, k, *sft in zip_longest(*streams):
            if p is None or k is None or (sft and sft[0] is None):
                raise ValueError("Missing questions, labels or supervision")
            q = example(p, k, split)
            addr = q.source, q.object, k["source_row"]
            if (
                (prior and prior >= q.id)
                or q.id in observed
                or k["parent_row"] in asked
                or addr in source_rows
                or k["block"] in seen_blocks
                or (
                    parent and (addr in addresses or q.id in holdouts or k["parent_id"] in holdouts)
                )
            ):
                raise ValueError("Repeating or protected source")
            prior = q.id
            observed.add(q.id)
            source_rows.add(addr)
            if q.task == "species":
                mask = tasks.fingerprint(q.prompt.rsplit("\n", 2)[0])
                if mask in selected_masks or (parent and mask in hidden):
                    raise ValueError("Repeated or protected masked text")
                selected_masks.add(mask)
            if sft and sft[0] != dict(
                id=q.id,
                task=q.task,
                group=q.group,
                source=q.source,
                prompt=p["prompt"],
                completion=[dict(role="assistant", content=q.answer)],
            ):
                raise ValueError("Wrong supervision")
            compositions.add(q.group)
            top, _ = rules.choose(dict(p, section="science"), frequencies)
            groups[k["block"]].append((q, top[0]))
            baseline[q.task] += int(top[0] == q.answer)
            answers[q.task][q.answer] += 1
            sources[q.task][q.source] += 1
            asked[k["parent_row"]] = (k, q)
        seen_blocks.update(groups)
        totals = Counter(map(block, groups.values()))
        info = plan["partitions"][split]
        if (
            sources != info["sources"]
            or len(asked) != info["rows"]
            or len(compositions) != info["compositions"]
            or info["source_rows"] != len(asked)
            or set(totals) != set(WIDTH)
            or baseline != totals
            or any(totals[t] != info["counts"][t]["blocks"] for t in totals)
            or fingerprint([q.id for _, q in asked.values()]) != info["order"]
        ):
            raise ValueError("Incorrect selection counts")
        stats[split] = dict(
            questions=len(asked),
            blocks=totals,
            controls=baseline,
            answers=dict(answers),
            source_count=len(set().union(*(set(x) for x in sources.values()))),
        )
        if parent:
            eligible_origins(parent, split, asked, counts)
        print(split, len(asked), "questions", len(groups), "blocks", flush=True)
    if parent and (counts.keys() != selected_masks or any(k != 1 for k in counts.values())):
        raise ValueError("Repeated species mask in parent")
    return dict(
        sha256=package.sha256,
        parent=parent.sha256 if parent else None,
        questions=len(observed),
        source_rows=len(source_rows),
        unique_masks=len(selected_masks),
        blocks=len(seen_blocks),
        splits=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--parent", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.root, a.parent) if d):
        p.error("Keep the report separate")
    report = verify(Snapshot(a.root, sha256=a.sha256), Snapshot(a.parent) if a.parent else None)
    if a.out:
        atomic_json(a.out, report)
        print(digest(a.out))
