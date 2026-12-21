"""Audit native site predictions against inputs and independent Cartesian energy steps."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile import steps
from atompile.fetch import atomic_json, digest
from nanollm import contact_probe, local_axes, site_replay, sites

METHODS = ("pretrained", "selected")


def check(result, options, views):
    """A sorted softmax list cannot be interpreted as if it were in alphabet order."""
    if (
        result["rotations"] != views
        or not 1 <= result["agreeing_views"] <= views
        or not 0 <= result["mean_legal_mass"] <= 1
        or not 0 <= result["unconstrained_legal_count"] <= views
    ):
        raise ValueError("Unexpected number of site predictions")
    for prefix in ("", "identity_"):
        p = result[prefix + "conditional"]
        if (
            set(p) != set(options)
            or any(not 0 <= x <= 1 for x in p.values())
            or abs(sum(p.values()) - 1) > 1e-5
            or max(options, key=p.get) != result[prefix + "answer"]
        ):
            raise ValueError("Choice differs from its recorded probabilities")
    if views == 1 and result["conditional"] != result["identity_conditional"]:
        raise ValueError("Unexpected averaging over a single orientation")


def control(query):
    """Use only the displayed offsets, including their three-decimal rounding."""
    prompt = query.render().splitlines()
    xyz = np.array([[float(v) for v in line.split()[1:]] for line in prompt[2:-2]])
    count = int((np.linalg.norm(xyz, axis=1) < 1.65).sum())
    if query.task == "angle":
        return query.options[np.searchsorted(sites.BINS, sites.angle(xyz))]
    if query.task == "shell":
        return query.options[min(5, count)]
    if query.task == "species":
        return "C" if count >= 2 else "H"
    raise ValueError("No geometric oracle for the force")


def scores(data, deltas):
    stats = {}
    for model in METHODS:
        tasks = {}
        for task in sites.TASKS:
            items = [r for r in data if r["task"] == task]
            answers = [r[model]["identity_answer"] for r in items]
            counts = Counter((r["target"], y) for r, y in zip(items, answers, strict=True))
            classes = sorted(set(r["target"] for r in items))
            table = {t: {a: v for (y, a), v in sorted(counts.items()) if y == t} for t in classes}
            tasks[task] = dict(
                predicted=dict(sorted(Counter(answers).items())),
                confusion=table,
                balanced_accuracy=float(
                    np.mean([row.get(k, 0) / sum(row.values()) for k, row in table.items()])
                ),
            )
        stats[model] = tasks
    # Use the same force prompt and first orientation at every site.
    rows = [r for r in data if r["task"] == "force"]
    curves = {}
    for rule in (*METHODS, "pbe", "uniform"):
        measured = []
        for step in local_axes.STEPS:
            values = []
            for row in rows:
                if rule == "uniform":
                    names = local_axes.NAMES
                else:
                    names = (row["target"] if rule == "pbe" else row[rule]["identity_answer"],)
                values.extend(
                    deltas[row["fragment"], row["center"], row["source_site"], step, n]
                    for n in names
                )
            measured.append(
                dict(
                    step_angstrom=step,
                    improved=float(np.sum(np.array(values) < 0) * len(rows) / len(values)),
                    mean_mev=float(np.mean(values) * 1000),
                )
            )
        curves[rule] = measured
    return stats, curves


def audit(a):
    proofs = json.loads(a.source.read_bytes())
    if (
        proofs["version"] != "site-transfer-v1"
        or not proofs["replay_verified"]
        or proofs["details"] != digest(a.details)
        or proofs["contacts"] != digest(a.contacts / "manifest.json")
        or proofs["designer"] != digest(a.adapter / "designer.json")
        or proofs["code"]
        != {
            p.name: digest(p)
            for p in (
                Path("scripts/measure_sites.py"),
                Path(sites.__file__),
                Path(contact_probe.__file__),
            )
        }
    ):
        raise ValueError("Different recordings, source, contact fragments or weights")
    probes = contact_probe.dataset(a.contacts)
    rows = json.loads(a.details.read_bytes())
    controls = Counter()
    views = 0
    for row, probe in zip(rows, probes, strict=True):
        desc = probe.describe()
        if {k: row[k] for k in desc} != desc:
            raise ValueError("Position, label or identity mismatch")
        count = 1 if probe.role == "other" else 24
        views += count
        for m in METHODS:
            check(row[m], probe.query.options, count)
        if probe.query.task != "force":
            controls[probe.query.task] += int(control(probe.query) == probe.target)
    if (
        proofs["summary"] != contact_probe.summarize(rows, METHODS)
        or proofs["three_sites"] != [r for r in rows if r["role"] != "other"]
        or proofs["questions"] != len(rows)
        or proofs["views"] != views
    ):
        raise ValueError("Different contact results")
    frames = pq.read_table(a.contacts / "interface_forces.parquet").to_pylist()
    xtb = {r["fragment"]: r for r in frames if r["shell"] == 2 and r["method"] == "xtb"}
    series, _ = steps.run(xtb, a.steps)
    changes = {
        (
            r["fragment"],
            r["center"],
            r["source_site"],
            r["step_angstrom"],
            local_axes.NAMES[local_axes.ACTIONS.index(r["answer"])],
        ): r["change_ev"]
        for r in series
        if r["frame"] == "file"
    }
    if len(changes) != 1536:
        raise ValueError("Missing movement controls")
    by_model, curves = scores(rows, changes)
    if a.export:
        frames = {digest(a.xyz / f"{name}.xyz"): name for name in sorted(xtb)}
        predictions = {}
        for row in rows:
            name, center, task = row["fragment"], row["center"], row["task"]
            record = {
                k: row[k]
                for k in ("source_site", "prompt_sha256", "target", "pretrained", "selected")
            }
            if task == "force":
                record["force_ev_a"] = row["force_ev_a"]
                record["energy_change_ev"] = [
                    [changes[name, center, row["source_site"], step, k] for k in local_axes.NAMES]
                    for step in local_axes.STEPS
                ]
            predictions[f"{name}/{center}/{task}"] = record
        data = dict(
            version=site_replay.FORMAT,
            designer=proofs["designer"],
            verification=digest(a.source),
            frames=frames,
            predictions=predictions,
        )
        for frame, name in frames.items():
            atoms = sites.read_xyz(a.xyz / f"{name}.xyz")
            for row in rows:
                if row["fragment"] != name:
                    continue
                task = row["task"]
                kwargs = dict(force=dict(method=proofs["method"]), shell=dict(cutoff=1.65)).get(
                    task, {}
                )
                query = sites.prepare(*atoms, row["center"], task, **kwargs)
                for n in {1, row["selected"]["rotations"]}:
                    site_replay.lookup(data, frame, query, n)
        site_replay.save(a.export, data)
        if site_replay.load(a.export) != data:
            raise ValueError("Contact archive changed during export")
    return dict(
        source=digest(a.source),
        steps={k: digest(a.steps / f"{k}.json") for k in sorted(xtb)},
        geometry_correct=dict(controls),
        sites=len(rows) // 4,
        by_model=by_model,
        cartesian_steps=curves,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("reports/fragment-transfer.json"))
    p.add_argument("--details", type=Path, default=Path("runs/diagnostics/sites.json"))
    p.add_argument("--contacts", type=Path, default=Path("artifacts/atompile/contacts"))
    p.add_argument("--steps", type=Path, default=Path("runs/steps"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm"))
    p.add_argument("--report", type=Path, default=Path("reports/site-controls.json"))
    p.add_argument("--xyz", type=Path, default=Path("examples/contacts"))
    p.add_argument("--export", type=Path, help="Save a compressed recording for nanollm query")
    args = p.parse_args()
    result = audit(args)
    atomic_json(args.report, result)
    print(result["geometry_correct"])
    print(result["cartesian_steps"])
