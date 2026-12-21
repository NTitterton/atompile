"""Reproduce each new question, including the changed species menus, from physical records."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa

from atompile import question, tasks
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint


def rows(snapshot, name, split):
    for b in snapshot.batches(name, split, batch_size=1024):
        yield from b.to_pylist()


def example(p, k, split):
    q = tasks.Example(
        split=split,
        group=k["group"],
        task=k["task"],
        source=k["source"],
        object=k["object"],
        source_rows=(k["source_row"],),
        prompt=p["prompt"][0]["content"],
        actions=tuple(p["choices"]),
        answer=k["answer"],
        details=k["details"],
    )
    if (
        p["prompt"] != [{"role": "user", "content": q.prompt}]
        or q.task != p["task"]
        or q.id != p["id"]
        or q.id != k["id"]
        or tasks.split_for(q.group) != split
        or q.task not in ("species", "population", "force")
    ):
        raise ValueError("Bad prompt or source link")
    return q


def read_all(source):
    groups = defaultdict(list)
    for split in tasks.SPLITS:
        pairs = zip(
            rows(source, "matched_questions", split),
            rows(source, "matched_keys", split),
            strict=True,
        )
        for prompt, key in pairs:
            ex = example(prompt, key, split)
            groups[ex.source, ex.object].append(ex)
    return groups


def check(package, parent):
    reader = question.Reader(parent)
    groups = read_all(package)
    verified = {}
    tables = set()
    counts = {k: Counter() for k in tasks.SPLITS}
    references = charges = 0
    ids = set()
    for j, src in enumerate(sorted(groups), start=1):
        queries = groups[src]
        for q, r in zip(queries, reader.resolve(queries), strict=True):
            if (
                q != r.question
                or q.id in verified
                or len(r.frames) != 1
                or (q.source == "ani2x") != bool(r.references)
                or (q.task == "population") != (r.signal is not None)
            ):
                raise ValueError("Bad physical replay")
            verified[q.id] = (r.lock_id, r.indices[0], q.answer)
            ids.add(r.lock_id)
            tables.update(r.tables)
            references += int(q.task == "force" and bool(r.references))
            charges += int(r.signal is not None)
            counts[q.split][q.task] += 1
        if j % 100 == 0 or j == len(groups):
            print(j, "of", len(groups), "objects", len(verified), "questions", flush=True)
    if (
        len(ids) != len(groups)
        or not verified
        or {k: sum(v.values()) for k, v in counts.items()} != package.counts["matched_questions"]
    ):
        raise ValueError("Incomplete verification")
    return dict(
        sha256=package.sha256,
        parent=parent.sha256,
        inputs=len(ids),
        tables=len(tables),
        questions=len(verified),
        alignment=references,
        population=charges,
        by_split=counts,
        links_sha256=fingerprint(verified),
        files_sha256=fingerprint({k: parent.files[k]["sha256"] for k in sorted(tables)}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--parent", type=Path, default=Path("artifacts/snapshots/v1/atompile"))
    p.add_argument("--out", type=Path, default=Path("reports/matched-physics.json"))
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.root, a.parent)):
        p.error("Keep the report separate")
    pa.set_cpu_count(1)
    meta = json.loads((Path(__file__).resolve().parents[1] / "configs/matched.json").read_bytes())
    result = check(Snapshot(a.root, sha256=a.sha256), Snapshot(a.parent, sha256=meta["parent"]))
    atomic_json(a.out, result)
    print(result["links_sha256"])
