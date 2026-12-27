"""How much of the winning installation survives in an imitation label?"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.workshop import examples

from . import archive, game, league, program, targets

TARGET = pa.schema(
    dict(
        id=pa.string(),
        candidate=pa.int8(),
        command=pa.string(),
        commanded=archive.BUILD,
        reuse=pa.string(),
        parent_score=pa.float64(),
        winner_score=pa.float64(),
        score=pa.float64(),
        parent_reward=pa.float64(),
        winner_reward=pa.float64(),
        reward=pa.float64(),
        parent_passed=pa.int8(),
        winner_passed=pa.int8(),
        passed=pa.int8(),
        common=pa.int8(),
        common_credit_change=pa.float64(),
        mean_credit=pa.float64(),
    )
)


def compare(item, results):
    before, after, command = (game.report(a) for a in (item.before, item.after, results))
    shared = [
        b["credit"] - a["credit"]
        for a, b in zip(item.before, results, strict=True)
        if a["admissible"] and b["admissible"]
    ]
    return dict(
        id=item.identity,
        candidate=item.choice,
        command=item.answer,
        commanded=asdict(item.command),
        reuse=item.reuse,
        parent_score=before["grade"],
        winner_score=after["grade"],
        score=command["grade"],
        parent_reward=before["training"],
        winner_reward=after["training"],
        reward=command["training"],
        parent_passed=before["passed"],
        winner_passed=after["passed"],
        passed=command["passed"],
        common=len(shared),
        common_credit_change=math.fsum(shared) if shared else None,
        mean_credit=command["mean_credit"],
    )


def tables(root, seed, arm):
    points = []
    motion = []
    transcripts = []
    for step, (doc, _, batch, results) in enumerate(targets.replay(root, seed, arm)):
        transcripts.append(archive.record(f"{seed}.{arm}.{step:03}", doc))
        for item, measured in zip(batch, results, strict=True):
            points.append(compare(item, measured))
            motion.extend(
                archive.launches(
                    item.identity,
                    item.choice,
                    item.command,
                    item.installation,
                    measured,
                    game.settings()["training"],
                )
            )
    t = pa.Table.from_pylist(points, schema=TARGET)
    if t.to_pylist() != points:
        raise ValueError("Changed target labels")
    return dict(
        targets=t,
        target_launches=archive.rows_to_table("launches", motion),
        target_records=archive.rows_to_table("transcripts", transcripts),
    )


def recover(db, root):
    def blocks(split):
        for batch in db.batches("target_records", split, batch_size=8):
            yield from batch.to_pylist()

    histories = {split: iter(blocks(split)) for split in db.counts["target_records"]}
    for seed, arm in examples.units():
        source = histories[examples.split(seed)]
        for i in range(targets.settings()["rounds"]):
            data = archive.restore(next(source), f"{seed}.{arm}.{i:03}")
            league.store(targets.location(root, seed, arm, i), data)
    if any(next(stream, None) is not None for stream in histories.values()):
        raise ValueError("Unexpected target record")


def aggregate(rows):
    if not rows:
        return None

    def changes(tag):
        key = tag + "score"
        delta = [r[key] - r["parent_score"] for r in rows]
        return dict(
            mean=math.fsum(r[key] for r in rows) / len(rows),
            gain=math.fsum(delta) / len(rows),
            better=sum(v > 0 for v in delta),
            tied=delta.count(0),
            worse=sum(v < 0 for v in delta),
            passes=sum(r[tag + "passed"] for r in rows),
            shaped_improvements=sum(r[tag + "reward"] > r["parent_reward"] for r in rows),
        )

    shared = sum(r["common"] for r in rows)
    good = [r for r in rows if r["winner_score"] > r["parent_score"]]
    kept = sum(r["score"] > r["parent_score"] for r in good)
    additional = sum(r["reuse"] == "new" for r in rows) * 4
    return dict(
        count=len(rows),
        selected_parent=sum(r["candidate"] == 0 for r in rows),
        promotions=sum(r["promoted"] for r in rows),
        changes=sum(r["changed"] for r in rows),
        distinct_promotions=len({r["winner"] for r in rows if r["promoted"]}),
        distinct_commands=len({r["command"] for r in rows}),
        distinct_edits=len({r["command"][3:] for r in rows}),
        new_launches=additional,
        reuse=dict(Counter(r["reuse"] for r in rows)),
        parent=changes("parent_"),
        winner=changes("winner_"),
        commanded=changes(""),
        retained=kept,
        retained_fraction=kept / len(good) if good else None,
        shared_with_parent=shared,
        credit_change_on_shared=math.fsum(r["common_credit_change"] or 0.0 for r in rows) / shared
        if shared
        else None,
    )


def overlap(train, valid):
    def compare_sets(key):
        left = Counter(r[key] for r in train)
        right = Counter(r[key] for r in valid)
        return dict(
            train=len(left),
            validation=len(right),
            common=len(left.keys() & right.keys()),
            seen=sum(right[x] for x in left),
        )

    return {key: compare_sets(key) for key in ("prompt", "parent", "stress", "command", "edit")}


def baselines(train, valid):
    if not train or not valid:
        return None

    def popular(words):
        hist = Counter(words)
        return min(hist, key=lambda k: (-hist[k], k))

    joined = "".join(popular(r["command"][i : i + 3] for r in train) for i in range(0, 18, 3))
    complete = popular(r["command"] for r in train)

    def count(expected):
        return dict(
            complete=sum(r["command"] == v for r, v in zip(valid, expected, strict=True)),
            fields={
                k: sum(
                    r["command"][3 * i : 3 * i + 3] == s[3 * i : 3 * i + 3]
                    for r, s in zip(valid, expected, strict=True)
                )
                for i, k in enumerate(program.FIELDS)
            },
        )

    return dict(
        n=len(valid),
        mode=complete,
        repeat=count([complete] * len(valid)),
        by_field=joined,
        independent=count([joined] * len(valid)),
        hold=count([r["hold"] for r in valid]),
    )


def result(root):
    rows = {"train": [], "validation": []}
    proofs = []
    for seed, arm in examples.units():
        for doc, decisions, trials, results in targets.replay(root, seed, arm):
            proofs.append(fingerprint(doc))
            for ex, t, z in zip(decisions, trials, results, strict=True):
                rows[examples.split(seed)].append(
                    dict(
                        **compare(t, z),
                        arm=arm,
                        seed=seed,
                        parent=fingerprint(t.parent.program),
                        winner=fingerprint(t.winner.program),
                        changed=t.command != t.parent,
                        promoted=t.winner != t.parent,
                        edit=t.answer[3:],
                        prompt=fingerprint(ex["input"]),
                        stress=fingerprint(t.installation.vector),
                        hold="000" + ex["actions"][0][3:],
                    )
                )
    return dict(
        plan=targets.PIN,
        script=digest(Path(__file__)),
        measurements=fingerprint(proofs),
        split={k: aggregate(rs) for k, rs in rows.items()},
        strategies={
            k: {
                arm: aggregate([v for v in rs if v["arm"] == arm])
                for arm in targets.settings()["arms"]
            }
            for k, rs in rows.items()
        },
        overlap=overlap(rows["train"], rows["validation"]),
        validation_baselines=baselines(rows["train"], rows["validation"]),
    )
