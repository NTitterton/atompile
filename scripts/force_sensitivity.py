"""Re-score unchanged test predictions with original ANI references. No model selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from atompile import ani_labels, evidence
from atompile.fetch import atomic_json, digest


def sensitive(predictions, labels, reported, selection):
    original, drop, revised = [], [], []
    covered = set()
    for r in predictions:
        if r["task"] != "force":
            continue
        guess = r["moves"][0]
        hit = int(guess == r["answer"])
        original.append(hit)
        if r["id"] not in labels:
            drop.append(hit)
            revised.append(hit)
            continue
        if r["id"] in covered:
            raise ValueError("Repeated prediction")
        covered.add(r["id"])
        ref = labels[r["id"]]
        if ref["stored_answer"] != r["answer"]:
            raise ValueError("Different original label")
        if ref["eligible"]:
            revised.append(int(guess == ref["reference_answer"]))
    metrics = reported["tasks"]["force"]
    average = sum(original) / len(original)
    science = [v["accuracy"] for k, v in reported["tasks"].items() if k not in selection]
    if (
        covered != set(labels)
        or not drop
        or len(original) != metrics["count"]
        or not math.isclose(average, metrics["accuracy"], abs_tol=1e-10)
        or not math.isclose(
            sum(science) / len(science), reported["components"]["science"], abs_tol=1e-10
        )
        or not math.isclose(
            sum(selection[k] * s for k, s in reported["components"].items()),
            reported["score"],
            abs_tol=1e-10,
        )
    ):
        raise ValueError("Mismatch with frozen scoring")
    result = {}
    for category, hits in (
        ("as_scored", original),
        ("omit_ani2x", drop),
        ("eligible_original", revised),
    ):
        value = sum(hits) / len(hits)
        delta = (value - average) / len(science)
        result[category] = dict(
            rows=len(hits),
            correct=sum(hits),
            accuracy=value,
            science=reported["components"]["science"] + delta,
            composite=reported["score"] + selection["science"] * delta,
        )
    return result


def run(a):
    lock = a.study / "locked.json"
    primary = a.study / "test" / "result.json"
    choices = json.loads(lock.read_bytes())
    report = json.loads(primary.read_bytes())
    if report["selection"] != choices:
        raise ValueError("Unmatched primary test")
    rule = json.loads(a.plan.read_bytes())["selection"]
    source = a.labels / "manifest.json"
    meta = json.loads(source.read_bytes())
    groups, proof = evidence.inputs(a.frozen, ["test"], selection=["ani2x"])
    ids = {ex.id for rows in groups.values() for *_, ex in rows if ex.task == "force"}
    file = a.labels / "test.parquet"
    if (
        any(meta["inputs"][k] != v for k, v in proof.items())
        or digest(file) != meta["files"]["test"]["sha256"]
        or not pq.ParquetFile(file).schema_arrow.equals(ani_labels.SCHEMA)
    ):
        raise ValueError("Reference and question set disagree")
    labels = {
        r["id"]: r
        for r in pq.ParquetFile(file).read().to_pylist()
        if r["collection"] == "continuation_science"
    }
    if ids != set(labels):
        raise ValueError("Missing references")
    output = dict(
        primary=digest(primary),
        lock=digest(lock),
        reference=digest(source),
        inputs=meta["counts"],
        recommended=choices["recommended"],
        selection=rule,
        models={},
    )
    for label, summary in report["results"].items():
        if label not in {
            "pretrained",
            "projection_sft",
            "projection_rl",
            "supervised",
            "self_play",
        }:
            raise ValueError("Unexpected comparison")
        path = a.study / "test" / (label + ".json")
        if digest(path) != summary["predictions_sha256"]:
            raise ValueError("Changed predictions")
        predictions = json.loads(path.read_bytes())
        output["models"][label] = sensitive(predictions, labels, summary, rule)
    atomic_json(a.report, output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("runs/continuation/gpt-oss"))
    p.add_argument("--plan", type=Path, default=Path("configs/continuation.json"))
    p.add_argument("--labels", type=Path, default=Path("artifacts/atompile/ani-labels"))
    p.add_argument("--frozen", type=Path, default=Path(".local/trial"))
    p.add_argument("--report", type=Path, default=Path("reports/force-sensitivity.json"))
    m = run(p.parse_args())
    print(m["recommended"], m["models"][m["recommended"]])
