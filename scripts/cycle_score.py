"""Evaluate sealed cycle-teaching fits on short screens and replay exported answer scores."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cycle_study as study
import placement_score as score
import placement_study as placement
import placement_verify as verify
import torch

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.posttrain import adapter

EXPORT = Path("artifacts/experiments/cycle-head")
REPORT = Path("reports/cycle-study.json")


def effects(results, cfg):
    contrasts = {}
    for stage in placement.SELECTIONS:
        control, mixed = ([results[arm, s, stage] for s in cfg["seeds"]] for arm in study.ARMS)
        paired = score.contrast(mixed, control, cfg)
        changes = {}
        for task in cfg["selection"]:
            counts = []
            for a, b in zip(mixed, control, strict=True):
                counts.append(
                    sum(
                        x["code"] != y["code"]
                        for x, y in zip(a, b, strict=True)
                        if x["task"] == task
                    )
                )
            changes[task] = counts
        contrasts[stage] = dict(**paired, changed=changes)
    return contrasts


def same_effects(a, b):
    """BLAS dot products differ by a few ulps across machines. Counts remain exact."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_effects(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_effects(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-15)
    return a == b


def expanded(a, lock, cfg, head):
    # Export the highest validation score *within* the new arm, even when the control wins.
    arm = study.ARMS[1]
    seed = lock["ranking"]["arms"][arm]["seed"]
    path = a.run / arm / str(seed) / "selected.safetensors"
    if not a.export.exists():
        if a.replay:
            raise FileNotFoundError(a.export)
        adapter.SparseLoRA.read(path, head).export(a.export, cfg["base"], head)
    return dict(
        arm=arm,
        seed=seed,
        files={
            k: digest(a.export / k) for k in ("adapter_config.json", "adapter_model.safetensors")
        },
    )


def run(a):
    cfg, _ = study.recipe(a.run)
    lock, runs = score.selected(a.run, cfg)
    control = study.check_control(runs)
    source = Snapshot(a.machines, sha256=cfg["machines"])
    results, base, reference, compact, head, held = score.collect(
        a.run, cfg, lock, runs, source, a.states
    )
    export = expanded(a, lock, cfg, head)
    model = verify.reconstructed(a.export, head, export, cfg)
    _, fresh = placement.assess(model, held, cfg)
    winner = (export["arm"], export["seed"], "selected")
    if fresh != results[winner]:
        raise ValueError("Export differs from the selected compact adapter")
    if not a.replay:
        report = dict(
            version=cfg["version"],
            cfg=cfg,
            context=lock["context"],
            selection=digest(a.run / "selection.json"),
            ranking=lock["ranking"],
            base=reference,
            heldout=held.identity,
            runs=compact,
            totals=score.total(compact),
            means=score.summarize(results, cfg),
            contrasts=effects(results, cfg),
            decisions=score.output_decisions(a.run, results, base),
            export=export,
            control_matches=control,
        )
        study.labels.write_once(a.report, report)
        print(
            "Short screens", report["contrasts"]["selected"]["delta"], export["arm"], export["seed"]
        )
        return
    report = json.loads(a.report.read_bytes())
    original, saved = verify.decisions(a, report, cfg, lock)
    if (
        report["heldout"] != held.identity
        or report["totals"] != score.total(compact)
        or export != report["export"]
        or control != report["control_matches"]
        or not same_effects(report["contrasts"], effects(saved, cfg))
    ):
        raise ValueError("Changed short evaluation report")
    checks = [verify.compare(base, original)]
    checks.extend(verify.compare(v, saved[k]) for k, v in results.items())
    counts = Counter()
    for check in checks:
        counts.update({k: v for k, v in check.items() if k != "max_mass_error"})
    note = dict(
        source=digest(a.report),
        exports=export,
        checked=len(checks),
        totals=dict(counts),
        max_mass_error=max(c["max_mass_error"] for c in checks),
        peft=verify.compare(fresh, saved[winner]),
    )
    if counts["choices"] or counts["legal"] or counts["top5"] or note["peft"]["choices"]:
        raise ValueError("Replay changed a decision")
    study.labels.write_once(a.replay, note)
    print("Verified", note["totals"], note["peft"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--run", type=Path, default=study.DEFAULT)
    p.add_argument("--states", type=Path, default=placement.states.STATES)
    p.add_argument("--boundaries", type=Path, default=placement.states.CACHE)
    p.add_argument("--export", type=Path, default=EXPORT)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    if any(
        q.resolve().is_relative_to(p.resolve())
        for q in (args.report, args.export, args.run, args.replay)
        if q
        for p in (args.machines, args.states, args.boundaries, placement.DEFAULT)
    ) or (
        args.replay
        and any(
            args.replay.resolve().is_relative_to(p.resolve())
            for p in (args.run, args.report, args.export)
        )
    ):
        p.error("Write results separately from source data")
    placement.states.CACHE = args.boundaries
    torch.set_num_threads(1 if args.replay else 2)
    torch.use_deterministic_algorithms(True)
    run(args)
