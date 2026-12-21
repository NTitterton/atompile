"""Independently recover every robust answer and preference from the exported rewards."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np

from atompile.atlas import referenced
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint

CFG = Path(__file__).resolve().parents[1] / "configs/robust.json"
SIZES = dict(bearing=4, gear=27, drive=36)


def stream(snapshot, table):
    for b in snapshot.batches(table, "train"):
        yield from b.to_pylist()


def checked(grid, source):
    n = grid["conditions"]
    task = grid["task"]
    moves = grid["legal_codes"]
    nominal = grid["nominal_column"]
    if (
        n != SIZES[task]
        or not 0 <= nominal < n
        or len(set(moves)) != len(moves)
        or grid["id"] != fingerprint(grid["prompt"])
        or any(grid[k] != source[k] for k in ("id", "task", "prompt", "group", "details"))
        or source["split"] != "train"
        or source["answer"] != grid["nominal_target"]
        or list(source["actions"]) != moves
    ):
        raise ValueError("Different training example or placement menu")
    v = np.array(grid["values"]).reshape(len(moves), n)
    if not np.isfinite(v).all() or np.abs(v).max() > 1.00001:
        raise ValueError("Impossible reward")
    # All three original screens score success above zero and failure below.
    good = v > 0
    masks = [sum(int(ok) << k for k, ok in enumerate(a)) for a in good]
    if masks != grid["pass_masks"]:
        raise ValueError("Feasibility and reward signs disagree")
    u = v[:, nominal] / 4 + v.mean(axis=1) / 4 + v.min(axis=1) / 2
    old = moves.index(grid["nominal_target"])
    ok = good.all(axis=1)
    if v[old, nominal] + 1e-7 < v[:, nominal].max() or ok.any() != (
        grid["robust_target"] is not None
    ):
        raise ValueError("Different winning status or nominal answer")
    stats = Counter(
        requests=1,
        actions=len(moves),
        checks=v.size,
        all_pass=int(ok.any()),
        nominal_fails=0,
        changed=0,
        rounded_argmax_changes=0,
    )
    if not ok.any():
        return stats, None, None
    new = moves.index(grid["robust_target"])
    if not ok[new] or u[new] + 1e-7 < u[ok].max():
        raise ValueError("Non-robust target")
    stats["rounded_argmax_changes"] = int(new != np.argmax(np.where(ok, u, -np.inf)))
    stats["changed"] = int(new != old)
    stats["nominal_fails"] = int(not ok[old])
    if not good[old, nominal]:
        raise ValueError("Both answers must pass at nominal settings")

    def finish(j):
        return [dict(role="assistant", content=moves[j])]

    base = dict(
        id=source["id"],
        task=task,
        group=source["group"],
        prompt=[dict(role="user", content=source["prompt"])],
    )
    sft = dict(**base, source="nanotube" if task == "bearing" else "moore", completion=finish(new))
    if ok[old]:
        return stats, sft, None
    pair = dict(
        **base,
        chosen=finish(new),
        rejected=finish(old),
        challenges=n,
        chosen_passes=n,
        rejected_passes=int(good[old].sum()),
        chosen_utility=u[new],
        rejected_utility=u[old],
    )
    return stats, sft, pair


def audit(source, pkg):
    note = json.loads(referenced(pkg.root, pkg.files, "provenance/labels.json").read_bytes())
    if (
        note["parent"] != source.sha256
        or set(pkg.counts) != {"grids", "supervised", "contrasts"}
        or any(set(s) != {"train"} for s in pkg.counts.values())
    ):
        raise ValueError("Wrong source or extra split")
    for k, sha in note["inputs"].items():
        row = source.files[k]
        if row["sha256"] != sha or row["split"] != "train" and row["config"] != "cad":
            raise ValueError("Unexpected data outside the training partition")
        referenced(source.root, source.files, k)
    design = {s["id"]: s for s in stream(source, "design")}
    if len(design) != source.counts["design"]["train"]:
        raise ValueError("Duplicate ID")
    results = {k: Counter() for k in SIZES}
    sft, pairs = stream(pkg, "supervised"), stream(pkg, "contrasts")
    for grid in stream(pkg, "grids"):
        stats, teacher, pair = checked(grid, design.pop(grid["id"]))
        results[grid["task"]].update(stats)
        if teacher and next(sft, None) != teacher:
            raise ValueError("Altered prompt or answer")
        if pair:
            value = next(pairs, None)
            if not value or value["chosen_utility"] <= value["rejected_utility"]:
                raise ValueError("Missing or reversed comparison")
            for k in ("chosen_utility", "rejected_utility"):
                if not math.isclose(value.pop(k), pair.pop(k), abs_tol=1e-7):
                    raise ValueError("Incorrect preference score")
            if pair != value:
                raise ValueError("Altered comparison")
    if design or next(chain(sft, pairs), None):
        raise ValueError("Extra or missing records")
    for task, values in note["counts"].items():
        if any(results[task][k] != v for k, v in values.items()):
            raise ValueError("Counts disagree with the label receipt")
    return dict(
        machines=source.sha256,
        supplement=pkg.sha256,
        bytes=sum(x.stat().st_size for x in pkg.root.rglob("*") if x.is_file()),
        counts=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("machines", type=Path)
    p.add_argument("robust", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(t.resolve()) for t in (a.machines, a.robust)):
        p.error("Use a report outside the datasets")
    pins = json.loads(CFG.read_bytes())
    result = audit(
        Snapshot(a.machines, sha256=pins["machines"]), Snapshot(a.robust, sha256=pins["source"])
    )
    atomic_json(a.out, result)
    print(result)
