"""Compare frozen force controls on the 512 hydrogen prompts in the reserved MD22 study."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import hydrogen_fit as fit
import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.records import SYMBOLS
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint
from nanollm import hydrogen as h
from nanollm import local_axes

ORIGINAL = ("away", "radial", "placement", "force")
ADDED = ("pair_prompt", "angular_prompt", "angular_eight", "angular_all")
FIELDS = [
    "source",
    "lock_id",
    "frame_row",
    "geometry_sha256",
    "atomic_numbers",
    "positions_angstrom",
    "pbc",
    "forces_ev_a",
]
FOLDER = Path("artifacts/snapshots/v1/atompile")


def prompt(text):
    """Use only the element and three displayed Cartesian components of each neighbor."""
    lines = text.splitlines()
    if not lines[0].startswith("Choose the force direction on H") or len(lines) != 13:
        raise ValueError("Expected eight displayed offsets for hydrogen")
    z = [1]
    x = [[0.0, 0.0, 0.0]]
    for line in lines[3:-2]:
        atom, a, b, c, _ = line.split()
        z.append({"H": 1, "C": 6}[atom])
        x.append([int(t) / 1000 for t in (a, b, c)])
    return h.features(z, x, 0)[1]


def best(v):
    i = int((local_axes.SIGNED @ v).argmax())
    return local_axes.ACTIONS[i]


def choose(q, frame, models):
    j = q["center"]
    z = frame["atomic_numbers"]
    x = np.array(frame["positions_angstrom"], float)
    axes = local_axes.isolated(x, j)
    if (
        q["source"] != frame["source"]
        or any(frame["pbc"])
        or z[j] != 1
        or q["geometry_sha256"] != frame["geometry_sha256"]
        or q["id"] != fingerprint(q["prompt"])
        or axes is None
        or axes.render("H", [SYMBOLS[t] for t in z], q["method"]) != q["prompt"]
        or not np.allclose(axes.basis.T, q["local_to_file"], atol=1.0e-10, rtol=0)
    ):
        raise ValueError("Original neighborhood does not agree with the direction prompt")
    visible = prompt(q["prompt"])
    shown = h.features([1, *[z[k] for k in axes.order]], np.vstack([np.zeros(3), axes.offsets]), 0)[
        1
    ]
    full = axes.basis.T @ h.features(z, x, j)[1]
    pair = models["pair"].coefficients
    angular = models["angular"].coefficients
    picks = dict(
        pair_prompt=best(visible @ pair),
        angular_prompt=best(visible @ angular),
        angular_eight=best(shown @ angular),
        angular_all=best(full @ angular),
    )
    force = np.asarray(frame["forces_ev_a"][j], float)
    scores = axes.moves @ force / np.linalg.norm(force)
    if (
        not np.array_equal(force, q["force_ev_a"])
        or not np.allclose(scores, q["alignment"], atol=1.0e-10, rtol=0)
        or q["answer"] != local_axes.ACTIONS[int(scores.argmax())]
    ):
        raise ValueError("Changed H reference")
    return dict(
        id=q["id"],
        source=q["source"],
        frame=q["frame"],
        block=q["block"],
        center=j,
        **{k: q[k] for k in (*ORIGINAL, "answer")},
        **picks,
        **dict(zip(local_axes.ACTIONS, q["alignment"], strict=True)),
    )


def aggregate(rows):
    def evaluate(q):
        summary = {}
        for actor in (*ORIGINAL, *ADDED, "answer"):
            values = [r[r[actor]] for r in q]
            summary[actor] = dict(
                correct=sum(r["answer"] == r[actor] for r in q),
                positive=sum(v > 0 for v in values),
                cosine=math.fsum(values) / len(q),
            )
        return dict(
            count=len(q),
            actors=summary,
            rounding=sum(r["angular_eight"] != r["angular_prompt"] for r in q),
            missing=sum(r["angular_eight"] != r["angular_all"] for r in q),
        )

    return dict(
        all=evaluate(rows),
        sources={
            s: evaluate([r for r in rows if r["source"] == s])
            for s in sorted({r["source"] for r in rows})
        },
    )


def run(a):
    models, meta = fit.locked()
    carbon = Snapshot(a.carbon, sha256=meta["cfg"]["carbon"])
    root = Snapshot(
        a.parent,
        sha256=json.loads(Path("reports/snapshots.json").read_bytes())["snapshots"]["atompile"][
            "sha256"
        ],
    )
    qs = [
        r
        for b in root.batches("md22_direction", "audit")
        for r in b.to_pylist()
        if r["element"] == "H"
    ]
    index = defaultdict(list)
    for q in qs:
        index[q["lock_id"], q["frame_row"]].append(q)
    if len(qs) != 512 or len(index) != 256 or {len(v) for v in index.values()} != {2}:
        raise ValueError("Unexpected MD22 sampling")
    out = {}
    for b in carbon.batches("carbon_forces", "audit", columns=FIELDS):
        for i, k in enumerate(
            zip(b["lock_id"].to_pylist(), b["frame_row"].to_pylist(), strict=True)
        ):
            if k in index:
                row = b.slice(i, 1).to_pylist()[0]
                for q in index.pop(k):
                    out[q["id"]] = choose(q, row, models)
    if index or len(out) != len(qs):
        raise ValueError("Did not grade every hydrogen site")
    rows = [out[q["id"]] for q in qs]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "hydrogen-directions.csv"
    path.write_text(buf.getvalue())
    result = dict(model=meta["model"], archive=root.sha256, csv=digest(path), **aggregate(rows))
    atomic_json(a.out / "hydrogen-directions.json", result)
    print(result["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, default=FOLDER)
    p.add_argument("--carbon", type=Path, default=fit.basis.CARBON)
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.parent, a.carbon)):
        p.error("Keep scores outside the input data")
    run(a)
