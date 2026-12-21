"""Reduce the checked Moving Contacts release to an offline energy and motion comparison."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_release import verify_files

from atompile.snapshot import Snapshot

TEMPLATE = Path(__file__).with_suffix(".html")
METHODS = ("airebo", "xtb", "pbe")
CHOICES = ("stay", "away", "toward")


def compact(q):
    if not q:
        return None
    a = q["away_delta_ev"]
    b = q["toward_delta_ev"]
    chosen = CHOICES.index(q["choice"])
    if chosen != np.argmin([0, a, b]) or q["answer"] != "ABC"[chosen]:
        raise ValueError("Different calculation winner")
    return [round(a * 1e8), round(b * 1e8), round(q["projected_ev_a"] * 1e6), chosen]


def pack(frags, obs, questions, pin):
    items = {}
    for q in questions:
        key = (q["geometry"], q["method"])
        if key in items:
            raise ValueError("Repeated geometry and method")
        items[key] = compact(q)
    paths = defaultdict(list)
    total = 0
    for i, r in enumerate(obs):
        if r["observation"] != i or r["split"] != "diagnostic":
            raise ValueError("Incorrect site address")
        j = r["geometry"]
        q = frags[j]
        if q["contact"] != r["contact"] or q["geometry"] != j:
            raise ValueError("Wrong geometry")
        p = np.asarray(q["positions_angstrom"])
        tangent = float(np.linalg.norm(p[q["parent"]] - p[q["bushing"]]))
        methods = [items.get((j, m)) for m in METHODS]
        if any(w is None for w in methods[:2]) or (methods[2] is not None and not r["pbe"]):
            raise ValueError("Incomplete paired trial or unexpected electronic control")
        key = (r["study"], r["design"], r["plan"], r["stage"], r["contact"])
        track = paths[key]
        if abs(r["time_ps"] - len(track) * 0.1) > 1e-9:
            raise ValueError("Uneven snapshot timing")
        total += 1
        track.append(
            [
                i,
                j,
                round(r["parent_gap_angstrom"] * 1e6),
                round(r["bushing_gap_angstrom"] * 1e6),
                round(tangent * 1e6),
                round(r["machine_projection_ev_a"] * 1e6),
                *methods,
                int(r["pbe"]),
            ]
        )
    segments = [
        dict(study=s, design=d, plan=p, stage=t, contact=h, points=points)
        for (s, d, p, t, h), points in paths.items()
    ]
    return dict(pin=pin, observations=total, fragments=len(frags), series=segments)


def read(folder, pin):
    verify_files(folder, pin)
    data = Snapshot(folder, sha256=pin)

    def rows(t):
        for b in data.batches(t, "diagnostic", batch_size=256):
            yield from b.to_pylist()

    payload = pack(list(rows("fragments")), rows("motion"), rows("questions"), pin)
    if payload["observations"] != 5008 or len(payload["series"]) != 128:
        raise ValueError("Incomplete mobile study")
    return payload


def attach_predictions(payload, values):
    """Join by observation, checking geometry and the exact reference decisions."""
    found = set()
    for g in payload["series"]:
        for p in g["points"]:
            i, j = p[:2]
            q = values[i]
            if (
                i in found
                or i != q["observation"]
                or j != q["geometry"]
                or bool(p[9]) != q["pbe"]
                or any(g[k] != q[k] for k in ("study", "design", "plan", "stage", "contact"))
                or [CHOICES[t[3]] if t else None for t in p[6:9]]
                != [q[m + "_choice"] for m in METHODS]
            ):
                raise ValueError("Wrong fragment, method or position for hydrogen prediction")
            for name in ("angular", "pair"):
                choice = q[name + "_choice"]
                p.append(
                    compact(
                        dict(
                            choice=choice,
                            answer="ABC"[CHOICES.index(choice)],
                            away_delta_ev=q[name + "_away_delta_ev"],
                            toward_delta_ev=q[name + "_toward_delta_ev"],
                            projected_ev_a=q[name + "_projected_ev_a"],
                        )
                    )
                )
            found.add(i)
    if found != set(values):
        raise ValueError("Unmatched predictions")


def add_controls(payload, report):
    import hydrogen_motion as hm

    from atompile.fetch import digest

    summary = json.loads(report.read_bytes())
    table = report.with_suffix(".csv.gz")
    if summary["sha256"] != payload["pin"] or summary["csv"] != digest(table):
        raise ValueError("Changed snapshot or hydrogen results")
    rows = list(hm.load(table))
    if summary["model"] != digest(hm.fit.MODEL) or len(rows) != payload["observations"]:
        raise ValueError("Changed model or observation count")
    attach_predictions(payload, dict(enumerate(rows)))
    payload["fit"] = summary["model"]


def render(payload):
    doc = TEMPLATE.read_text()
    marker = "__MOVING_CONTACTS__"
    if doc.count(marker) != 1:
        raise ValueError("Invalid template")
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return doc.replace(marker, text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--hydrogen", type=Path, help="Verified hydrogen-motion.json next to its .csv.gz"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.folder.resolve()) or a.out.resolve() == TEMPLATE.resolve():
        p.error("Use a separate output")
    content = read(a.folder, a.sha256)
    if a.hydrogen is not None:
        if a.out.resolve() in {a.hydrogen.resolve(), a.hydrogen.with_suffix(".csv.gz").resolve()}:
            p.error("Keep the comparison and its report separate")
        add_controls(content, a.hydrogen)
    page = render(content)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page)
    print(a.out, len(page.encode()))
