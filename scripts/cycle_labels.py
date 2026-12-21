"""Reconstruct changes to the supervised answers from either grade tables or solver records."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import check_cycles as check
import robust_results as results
import robust_turns as turns
from robust_package import grades

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cycle-study.json"
ORIGINAL = ROOT / "configs/placement-study.json"
TRANSFER = ROOT / "configs/transfer.json"
PREVIOUS = ROOT / "reports/placement-study.json"
TARGETS = Path("runs/cycle-study/targets.json")


def settings():
    cfg = json.loads(CONFIG.read_bytes())
    for key, path in (
        ("settings", ORIGINAL),
        ("teachers", turns.CFG),
        ("transfer", TRANSFER),
        ("control", PREVIOUS),
    ):
        if digest(path) != cfg[key]:
            raise ValueError(f"Different source for {key}")
    return cfg


def source_records(a, cfg, protocol):
    labels = Snapshot(a.labels, sha256=protocol["source"])
    if a.raw.name != cfg["simulator"]:
        raise ValueError("Different simulator build")
    inputs = turns.study(a.machines, a.labels, protocol)
    saved = results.calibration(labels, inputs[1])
    panel = results.collect(a.raw, protocol, inputs, saved, phases=results.PHASES[:2])
    if results.physical(panel)["sha256"] != cfg["physical"]:
        raise ValueError("Changed simulator readings")
    for i, row in panel.rows.items():
        yield from grades(i, row)


def source_dataset(a, cfg, protocol):
    source = Snapshot(a.package, sha256=a.sha256)
    check.check(source)
    report = json.loads((a.package / "provenance/results.json").read_bytes())
    if report["plan"]["context"] != cfg["simulator"]:
        raise ValueError("Different simulator build")
    requests = {r["id"]: r for r in check.rows(source, "requests")}
    motions = {r["token"]: r for r in check.rows(source, "motions")}
    physical = {}
    for r in check.rows(source, "grades"):
        if r["phase"] not in results.PHASES[:2]:
            continue
        k = r["token"]
        if k not in physical:
            request = requests[r["id"]]
            physical[k] = check.grade(
                protocol, check.check_request(request), request, r, motions[k]
            )
        yield r
    if fingerprint(physical) != cfg["physical"]:
        raise ValueError("Different primary or calibration measurements")


def decisions(rows, cases):
    groups = defaultdict(dict)
    for r in rows:
        if r["phase"] != "primary":
            continue
        k = r["teacher"], r["condition"]
        i = r["id"]
        if (
            k in groups[i]
            or not math.isfinite(r["delivery"])
            or (not r["admissible"] and r["delivery"] != 0)
        ):
            raise ValueError("Duplicate or invalid grade")
        groups[i][k] = r
    wanted = {(arm, case) for arm in results.ARMS for case in cases}
    for i, group in sorted(groups.items()):
        if group.keys() != wanted:
            raise ValueError("Incomplete comparison")
        codes = {}
        scores = {}
        passes = {}
        for arm in results.ARMS:
            block = [group[arm, k] for k in cases]
            choices = {r["code"] for r in block}
            if len(choices) != 1:
                raise ValueError("A teacher must choose before observing the condition")
            codes[arm] = choices.pop()
            scores[arm] = [r["delivery"] for r in block]
            passes[arm] = sum(r["admissible"] for r in block)
        short, old = results.ARMS
        delta = math.fsum(y - x for x, y in zip(scores[short], scores[old], strict=True)) / len(
            cases
        )
        if codes[short] == codes[old] and (
            scores[short] != scores[old] or passes[short] != passes[old]
        ):
            raise ValueError("Changed score for the same placement")
        use = old if delta > 0 else short
        yield dict(
            id=i,
            **codes,
            cycle_target=codes[use],
            difference=delta,
            stress_delivery=math.fsum(scores[short]) / len(cases),
            cycle_delivery=math.fsum(scores[use]) / len(cases),
            stress_passes=passes[short],
            cycle_passes=passes[use],
        )


def prepare(records, cfg):
    spec = cfg["training"]
    changed = sum(r["cycle_target"] != r["robust_target"] for r in records)
    if (
        len(records) != spec["eligible"]
        or changed != spec["changed"]
        or len({r["id"] for r in records}) != len(records)
        or spec["source"] != "primary"
        or spec["tie"] != "robust_target"
    ):
        raise ValueError("Wrong label population")
    n = len(records)
    summary = dict(eligible=n, changed=changed, ties=sum(r["difference"] == 0 for r in records))
    for name in ("stress", "cycle"):
        passes = Counter(r[name + "_passes"] for r in records)
        summary[name] = dict(
            mean=math.fsum(r[name + "_delivery"] for r in records) / n,
            passes=sum(k * v for k, v in passes.items()),
            all_four=passes[4],
        )
    return dict(
        source=cfg["physical"], targets=records, summary=summary, sha256=fingerprint(records)
    )


def write_once(path, item):
    if path.exists():
        if json.loads(path.read_bytes()) != item:
            raise ValueError(f"Refusing to replace a different record at {path}")
    else:
        atomic_json(path, item)


def run(a):
    cfg = settings()
    protocol = json.loads(turns.CFG.read_bytes())
    source = source_records if a.raw else source_dataset
    output = prepare(list(decisions(source(a, cfg, protocol), protocol["cases"])), cfg)
    write_once(a.out, output)
    print(output["sha256"], output["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path)
    source.add_argument("--package", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--labels", type=Path, default=Path("artifacts/experiments/robust"))
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--out", type=Path, default=TARGETS)
    a = p.parse_args()
    if bool(a.package) != bool(a.sha256) or any(
        a.out.resolve().is_relative_to(x.resolve())
        for x in (a.raw, a.package, a.labels, a.machines)
        if x is not None
    ):
        p.error("Pin packaged data with --sha256 and use a separate output")
    run(a)
