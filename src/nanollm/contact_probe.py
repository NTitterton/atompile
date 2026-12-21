"""Transfer probes on independently calculated gear fragments. No trainable parameters."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from atompile import contact

from . import sites

LEVEL = "pbe-def2-svp-1"
METHOD = "PBE-D3(BJ)/def2-SVP"


@dataclass
class Probe:
    fragment: str
    source_site: int
    role: str
    query: sites.Query
    target: str
    eligible: bool
    direction: list[float] | None

    def describe(self):
        return dict(
            fragment=self.fragment,
            source_site=self.source_site,
            role=self.role,
            task=self.query.task,
            center=self.query.center,
            target=self.target,
            eligible=self.eligible,
            force_ev_a=self.direction,
            prompt_sha256=hashlib.sha256(self.query.render().encode()).hexdigest(),
        )


def questions(row):
    if row["method"] != LEVEL or row["shell"] != 2 or row["formula"] != "C27H30":
        raise ValueError("Expected a 57-atom PBE fragment")
    z = row["atom_numbers"]
    x = row["positions_angstrom"]
    roles = dict(zip(row["center"], ("hydrogen", "parent", "bushing"), strict=True))
    for index, source_site in enumerate(row["source_ids"]):
        for task in sites.TASKS:
            kwargs = {"force": {"method": METHOD}, "shell": {"cutoff": 1.65}}.get(task, {})
            query = sites.prepare(z, x, index, task, **kwargs)
            direction = None
            if task == "force":
                direction = row["force_ev_a"][index]
                vector = np.asarray(direction)
                values = sorted(np.abs(vector))
                eligible = 0.05 < np.linalg.norm(vector) < 30 and values[1] <= 0.93 * values[2]
                target = query.options[sites.signed_label(vector)]
            else:
                eligible = (
                    not query.reference.get("near_boundary", False)
                    and query.reference.get("within", 1) > 0
                )
                target = query.reference["answer"]
            yield Probe(
                row["fragment"],
                source_site,
                roles.get(index, "other"),
                query,
                target,
                bool(eligible),
                direction,
            )


def dataset(folder):
    contact.validate(folder)
    rows = pq.ParquetFile(folder / "interface_forces.parquet").read().to_pylist()
    probes = [
        item
        for row in rows
        if row["method"] == LEVEL and row["shell"] == 2
        for item in questions(row)
    ]
    if (
        len(probes) != 512
        or len({(p.fragment, p.source_site, p.query.task) for p in probes}) != 512
    ):
        raise ValueError("Missing or duplicated original sites")
    return probes


def schedule(probes):
    """All original sites in the file orientation, plus all views of the H and two carbons."""
    turns = list(sites.axes())
    for i, item in enumerate(probes):
        for j, rot in enumerate(turns if item.role != "other" else turns[:1]):
            yield (i, j), item.query.render(rot)


def aggregate(probes, predictions):
    turns = list(sites.axes())
    out = []
    for i, item in enumerate(probes):
        rotations = turns if item.role != "other" else turns[:1]
        outputs = (predictions[i, j] for j in range(len(rotations)))
        out.append(item.query.aggregate(outputs, rotations))
    return out


def summarize(rows, names):
    groups = defaultdict(list)
    for row in rows:
        groups["all_native", row["task"]].append(row)
        if row["eligible"]:
            groups["eligible", row["task"]].append(row)
        if row["role"] != "other":
            groups["three_sites", row["task"]].append(row)
    report = defaultdict(dict)
    for (group, task), samples in sorted(groups.items()):
        counts = Counter(r["target"] for r in samples)
        result = dict(
            total=len(samples),
            target_counts=dict(sorted(counts.items())),
            most_frequent=max(counts.values()),
        )
        for name in names:
            p = [row[name] for row in samples]
            single = sum(
                item["identity_answer"] == r["target"] for item, r in zip(p, samples, strict=True)
            )
            measurement = dict(
                correct=single,
                mean_target_probability=float(
                    np.mean(
                        [
                            item["identity_conditional"][r["target"]]
                            for item, r in zip(p, samples, strict=True)
                        ]
                    )
                ),
            )
            if group == "three_sites":
                measurement.update(
                    ensemble_correct=sum(
                        item["answer"] == r["target"] for item, r in zip(p, samples, strict=True)
                    ),
                    agreement=float(
                        np.mean([item["agreeing_views"] / item["rotations"] for item in p])
                    ),
                    mean_total_variation=float(
                        np.mean([item["mean_total_variation"] for item in p])
                    ),
                    mean_legal_mass=float(np.mean([item["mean_legal_mass"] for item in p])),
                )
            result[name] = measurement
        report[group][task] = result
    return dict(report)
