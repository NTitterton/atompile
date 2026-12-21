"""Test the frozen Carbon fits on a displacement of one H in the moving support."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path

import check_moving as mobile
import hydrogen_fit as fit
import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.hydrogen import features

SOURCE = Path("artifacts/experiments/moving-contacts")
RECEIPT = Path("reports/moving-package.json")
NAME = "hydrogen-motion"
ARMS = ("angular", "pair", "small", "omit")
CHOICES = ("stay", "away", "toward")
FIELDS = ("projected_ev_a", "away_delta_ev", "toward_delta_ev", "choice")
BASE = (
    "observation",
    "geometry",
    "contact",
    "study",
    "design",
    "plan",
    "stage",
    "time_ps",
    "primary",
    "pbe",
    "bushing_gap_angstrom",
)
METHODS = (*ARMS, "airebo", "xtb", "pbe")


def select(away, toward):
    if not all(map(math.isfinite, [away, toward])):
        raise ValueError("An incomplete pair of displacements has no best action")
    return CHOICES[int(np.argmin([0.0, away, toward]))]


def response(row, matrix):
    """One energy basis for all four models. A positive projection points away."""
    z = row["atomic_numbers"]
    x = np.array(row["positions_angstrom"], float)
    h = row["center"]
    u = x[h] - x[row["bushing"]]
    u /= np.linalg.norm(u)
    mobile.close(u, row["move_unit"])
    e0, f0 = features(z, x, h)
    values = [u @ f0 @ matrix]
    for step in (0.01, -0.01):
        y = x.copy()
        y[h] += step * u
        values.append((features(z, y, h)[0] - e0) @ matrix)
    result = {}
    for arm, y in zip(ARMS, np.transpose(values), strict=True):
        # Store fixed precision to aid cross-platform reproduction. Reject any changed choice.
        proj, away, toward = (round(float(t), 9) for t in y)
        choice = select(away, toward)
        if not math.isfinite(proj) or choice != select(*y[1:]):
            raise ValueError("Rounding changed a decision or projection invalid")
        result[arm] = [proj, away, toward, choice]
    return result


def predict(frags, models):
    matrix = np.array([models[arm].coefficients for arm in ARMS]).T
    return {j: response(row, matrix) for j, row in frags.items()}


def combine(obs, predicted, answers):
    known = set()
    for q in answers:
        key = q["geometry"], q["method"]
        if q["method"] not in mobile.METHODS or key in known:
            raise ValueError("Unknown or repeated reference")
        known.add(key)
        values = [q[t] for t in FIELDS]
        if values[3] != select(*values[1:3]):
            raise ValueError("Inconsistent label")
        predicted[key[0]][key[1]] = values
    if set(predicted) != {q["geometry"] for q in obs}:
        raise ValueError("Extra or missing prediction")
    for r in obs:
        a = predicted[r["geometry"]]
        if not set((*ARMS, "xtb", "airebo")) <= set(a) or ("pbe" in a and not r["pbe"]):
            raise ValueError("Missing step or unexpected PBE")
        entry = {k: r[k] for k in BASE}
        for m in METHODS:
            for k, v in zip(FIELDS, a.get(m, [None] * 4), strict=True):
                entry[m + "_" + k] = v
        yield entry


def delta(row, m, move):
    if move == "stay":
        return 0.0
    if move not in CHOICES:
        raise ValueError("Unknown displacement")
    return row[f"{m}_{move}_delta_ev"]


def evaluate(rows, actor, ref):
    choices = Counter()
    loss, change, force, energy = [], [], [], []
    agree = same = 0
    for r in rows:
        pick = r[actor + "_choice"] if actor in METHODS else actor
        best = r[ref + "_choice"]
        if best is None or pick is None:
            continue
        if best not in CHOICES or pick not in CHOICES:
            raise ValueError("Unexpected decision")
        choices[pick] += 1
        agree += pick == best
        d = delta(r, ref, pick)
        change.append(d)
        loss.append(d - delta(r, ref, best))
        if actor in METHODS:
            a, b = r[actor + "_projected_ev_a"], r[ref + "_projected_ev_a"]
            force.append(abs(a - b))
            same += int(np.sign(a) == np.sign(b))
            for move in CHOICES[1:]:
                energy.append(abs(delta(r, ref, move) - delta(r, actor, move)))

    def mean(seq):
        return math.fsum(seq) / len(seq) if seq else None

    if any(x < 0 for x in loss) or not all(map(math.isfinite, [*loss, *change, *force, *energy])):
        raise ValueError("Invalid regret or nonfinite measurement")
    return dict(
        n=len(loss),
        choices=dict(choices),
        agree=agree,
        lower=sum(x < 0 for x in change),
        higher=sum(x > 0 for x in change),
        within_mev=sum(x <= 0.001 for x in loss),
        mean_regret_ev=mean(loss),
        max_regret_ev=max(loss, default=None),
        mean_delta_ev=mean(change),
        projection_mae_ev_a=mean(force),
        same_sign=same if force else None,
        step_mae_ev=mean(energy),
    )


def scores(rows):
    def by(rows, ref="xtb"):
        return {m: evaluate(rows, m, ref) for m in (*ARMS, "airebo", "xtb", *CHOICES)}

    primary = [r for r in rows if r["primary"]]
    near = [r for r in primary if r["bushing_gap_angstrom"] <= 1.65]
    far = [r for r in primary if r["bushing_gap_angstrom"] > 1.65]
    pbe = [r for r in rows if r["pbe"]]
    groups = dict(
        all_observations=rows,
        distinct=list({r["geometry"]: r for r in rows}.values()),
        primary=primary,
        primary_near=near,
        primary_far=far,
        primary_distinct=list({r["geometry"]: r for r in primary}.values()),
        bath=[r for r in rows if r["stage"] == "bath"],
        driven_start=[r for r in rows if r["stage"] == "driven" and r["time_ps"] == 0],
        unheated=[r for r in rows if r["plan"] in ("zero", "half") and r["time_ps"] > 0],
    )
    if [len(s) for s in (rows, groups["distinct"], primary, near, far, pbe)] != [
        5008,
        4908,
        3360,
        960,
        2400,
        8,
    ]:
        raise ValueError("Changed split")
    return dict(
        xtb={name: by(group) for name, group in groups.items()},
        xtb_by_study={
            s: by([r for r in primary if r["study"] == s])
            for s in sorted({r["study"] for r in primary})
        },
        airebo={
            name: by(group, "airebo")
            for name, group in groups.items()
            if name.startswith("primary")
        },
        pbe=by(pbe, "pbe"),
        incomplete=[r["geometry"] for r in pbe if r["pbe_choice"] is None],
        midpoints=pbe,
    )


def save(rows, path):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with (
        path.open("xb") as out,
        gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0, compresslevel=6) as f,
    ):
        f.write(stream.getvalue().encode("utf-8"))
    return digest(path)


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            for k in ("observation", "geometry"):
                row[k] = int(row[k])
            for k in ("primary", "pbe"):
                row[k] = {"True": True, "False": False}[row[k]]
            for k in ("bushing_gap_angstrom", "time_ps"):
                row[k] = float(row[k])
            if row["observation"] != i or row["primary"] != (
                row["stage"] == "driven"
                and row["time_ps"] > 0
                and row["plan"] in ("warm-a", "warm-b")
            ):
                raise ValueError("Changed observation order or primary flag")
            for m in METHODS:
                keys = [m + "_" + k for k in FIELDS]
                if m == "pbe" and not any(row[t] for t in keys):
                    row.update(dict.fromkeys(keys))
                    continue
                for t in keys[:3]:
                    row[t] = float(row[t])
                if row[keys[3]] != select(row[keys[1]], row[keys[2]]):
                    raise ValueError("Choice disagrees with reported energy")
            yield row


def run(folder, out):
    models, meta = fit.locked()
    pin = json.loads(RECEIPT.read_bytes())["sha256"]
    t = Snapshot(folder, sha256=pin)
    mobile.verify_files(folder, pin)
    prov = folder / "provenance"
    ref = json.loads((prov / "fragments.json").read_bytes())
    study = json.loads((prov / "study.json").read_bytes())
    measured = json.loads((prov / "summary.json").read_bytes())
    if study["move_angstrom"] != 0.01 or study["choices"] != list(CHOICES):
        raise ValueError("Wrong step")
    frags = mobile.collect(t, ref)
    obs = mobile.observations(t, frags)[0]
    rows = list(combine(obs, predict(frags, models), mobile.load(t, "questions")))
    results = scores(rows)
    for k in ("primary", "primary_near", "primary_far", "unheated", "bath", "all_observations"):
        for name in ("airebo", *CHOICES):
            for field, expected in measured[k]["controls"][name].items():
                if results["xtb"][k][name][field] != expected:
                    raise ValueError((k, name, field, expected))
    out.mkdir(parents=True, exist_ok=True)
    path = out / (NAME + ".csv.gz")
    sig = save(rows, path)
    if rows != list(load(path)):
        raise ValueError("Table round trip failed")
    atomic_json(out / (NAME + ".json"), dict(sha256=pin, model=meta["model"], csv=sig, **results))
    print("angular", results["xtb"]["primary"]["angular"])
    print("PBE", results["pbe"]["angular"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.folder.resolve()):
        p.error("Keep results outside the dataset")
    run(a.folder, a.out)
