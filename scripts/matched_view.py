"""Prepare training-only examples for the offline Matched Science comparison."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from matched_physics import example, rows

from atompile import science_rules as rules
from atompile.fetch import digest
from atompile.snapshot import Snapshot

BASE = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_suffix(".html")
OUTPUT = BASE / "examples/data/matched.html"
MARK = "<!-- TRAINING_RECORDS -->"


def angles(block):
    """Rank one shared orthographic view by projected separations, without the answer key."""
    xyz = np.asarray([[[0, 0, 0], *[a[1:] for a in r["sites"]]] for r in block])
    a, b = np.triu_indices(xyz.shape[1], 1)
    delta = (xyz[:, a] - xyz[:, b]).reshape(-1, 3)
    grid = np.array([(yaw, pitch) for yaw in range(10, 175, 10) for pitch in range(-70, 76, 10)])
    yaw, pitch = np.deg2rad(grid).T
    view = np.column_stack(
        [-np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)]
    )
    d = np.sum(delta**2, axis=1)[:, None] - (delta @ view.T) ** 2
    size = np.max(np.linalg.norm(xyz, axis=2))
    clipped = np.clip(d / (size * 0.27) ** 2, 0, 1)
    score = np.round(np.mean(clipped, axis=0) + 0.1 * clipped.min(axis=0), 10)
    return grid[np.argmax(score)].tolist()


def site_record(q):
    body, letters, names = rules.parts(q.prompt)
    head, _, *lines = body.splitlines()
    sites = [[line.split()[0], *rules.xyz(line)] for line in lines]
    item = dict(sites=sites, menu=list(names))
    if q.task == "force":
        match = re.search(r" on ([A-Za-z]+) at the origin", head)
        if not match:
            raise ValueError("Missing force site")
        item.update(center=match.group(1), force=json.loads(q.details)["target_force_ev_a"])
        v = np.array(item["force"])
        k = int(np.argmax(abs(v)))
        if letters[2 * k + int(v[k] < 0)] != q.answer:
            raise ValueError("Incorrect force arrow")
    return item


def comparison(q):
    labels = rules.parts(q.prompt)[2]
    ions = rules.centers(labels)
    if ions[0] != ions[1]:
        raise ValueError("Unpaired charge example")
    lists = []
    for label in labels:
        parts = label.split()[2:]
        lists.append([[e, d] for e, d in zip(parts[::2], parts[1::2], strict=True)])
    charges = json.loads(q.details)["lowdin_e"]
    if q.actions[int(charges[0] < charges[1])] != q.answer:
        raise ValueError("Incorrect charge ordering")
    return dict(center=ions[0], lists=lists, charges=charges)


def choose(data, priors):
    selected = {}
    for batch in data.batches(
        "matched_keys", "train", columns=["task", "block", "source"], batch_size=1024
    ):
        for k in batch.to_pylist():
            tag = (k["task"], k["source"])
            selected.setdefault(tag, k["block"])
    chosen = set(selected.values())
    lines = defaultdict(list)
    expected = Counter()
    # Only training IDs are eligible. Select the first complete group of each source and task.
    for i, (p, k) in enumerate(
        zip(
            rows(data, "matched_questions", "train"),
            rows(data, "matched_keys", "train"),
            strict=True,
        )
    ):
        b = k["block"]
        if b not in chosen:
            continue
        q = example(p, k, "train")
        item = comparison(q) if q.task == "population" else site_record(q)
        reply = rules.choose(dict(p, section="science"), priors)[0][0]
        expected[b] += int(reply == q.answer)
        lines[b].append(
            dict(
                **item,
                prompt=q.prompt,
                answer=q.answer,
                pick=reply,
                matched=i,
                parent=k["parent_row"],
                id=q.id,
            )
        )
    preferred = dict(species="lemat-traj", force="omc25", population="omol25")
    output = {t: [] for t in preferred}
    for (task, src), b in sorted(
        selected.items(), key=lambda x: (x[0][1] != preferred[x[0][0]], x[0])
    ):
        members = lines[b]
        if (
            expected[b] != 1
            or len({r["pick"] for r in members}) != 1
            or sorted(r["answer"] for r in members)
            != list("ABCDEF"[: {"species": 4, "force": 6, "population": 2}[task]])
        ):
            raise ValueError("Unexpected group or control performance")
        view = angles(members) if task != "population" else None
        output[task].append(dict(name=src, view=view, members=members))
    return output


def render(source):
    report = BASE / "reports"
    checks = json.loads((report / "matched-audit.json").read_bytes())
    data = Snapshot(source, sha256=checks["sha256"])
    counts = json.loads((report / "science-priors.json").read_bytes())
    samples = choose(data, counts["counts"])
    meta = json.loads((report / "matched.json").read_bytes())["partitions"]["train"]
    if any(
        {x["name"] for x in groups} != meta["sources"][k].keys() for k, groups in samples.items()
    ):
        raise ValueError("Missing training source")
    body = json.dumps(
        dict(samples=samples, sha256=data.sha256),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    text = TEMPLATE.read_text()
    if text.count(MARK) != 1:
        raise ValueError("Expected one insertion point")
    return text.replace(MARK, body.replace("<", r"\u003c"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/experiments/matched"))
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    html = render(a.source)
    if a.check:
        if a.out.read_text() != html:
            raise ValueError("Changed training examples")
    else:
        if a.out.resolve().is_relative_to(a.source.resolve()):
            p.error("Keep output separate")
        a.out.write_text(html)
    print(len(html), digest(a.out))
