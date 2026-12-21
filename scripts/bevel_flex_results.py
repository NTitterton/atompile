"""Compare paired static mesh loads at matched and independently located peak poses."""

from __future__ import annotations

import argparse
import csv
import io
import math
from collections import Counter
from pathlib import Path

import bevel_relax as relax
import numpy as np

from atompile.fetch import atomic_json, digest

DEST = Path("reports/bevel-flex.json")


def stats(values):
    if not len(values):
        return None
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("Expected finite scalars")
    return dict(
        n=len(v),
        mean=float(v.mean()),
        median=float(np.median(v)),
        min=float(v.min()),
        max=float(v.max()),
    )


def compare(groups, cfg):
    """Include complete installations only. Keep both signs and all requested poses."""
    if not groups:
        return dict(installations=0)
    keys = sorted(groups)
    match = np.array([groups[q] for q in keys], dtype=np.float64)
    if (
        match.ndim != 3
        or match.shape[2] != 2
        or match.shape[1] not in (2, 4)
        or not np.isfinite(match).all()
    ):
        raise ValueError("Incomplete paired sets")
    selected, control = match.mean(1).T
    delta = selected - control
    bs = cfg["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(bs["seed"]))
    boots = delta[rng.integers(len(keys), size=(bs["draws"], len(keys)))].mean(1)
    return dict(
        installations=len(keys),
        cases=keys,
        comparisons_per_case=match.shape[1],
        selected=stats(selected),
        control=stats(control),
        difference=stats(delta),
        lower=int((delta < 0).sum()),
        higher=int((delta > 0).sum()),
        interval=np.percentile(boots, bs["interval"], method="linear").tolist(),
        per_installation=delta.tolist(),
    )


def matching(rows, cfg, mode, comparison):
    drive, ref, other = (cfg[k] for k in ("selected", "reference", "unrotated"))
    control = other if comparison == "tube" else ref
    poses = cfg["poses"]
    by_key = {}
    for r in rows:
        j, k = r["job"], r["pose"]
        if k["stage"] != poses["stage"] or j["mode"] != mode:
            continue
        token = (k["case"], k["direction"], k["source"], j["index"])
        if token in by_key:
            raise ValueError("Repeated contact cell")
        by_key[token] = None if r["excluded"] else r
    if comparison == "own":
        pairs = [(drive, ref)]
    elif comparison in ("matched", "tube"):
        pairs = [(p, p) for p in poses["source"]]
    else:
        raise ValueError("Unknown comparison")
    cases = {}
    for case in range(poses["cases"]):
        block = []
        for sign in poses["directions"]:
            for source_a, source_b in pairs:
                a = by_key[case, sign, source_a, drive]
                b = by_key[case, sign, source_b, control]
                if a is not None and b is not None:
                    block.append((a, b))
        if len(block) == len(pairs) * len(poses["directions"]):
            cases[case] = block

    def metric(phase, fn):
        return compare(
            {c: [[fn(a[phase]), fn(b[phase])] for a, b in pairs] for c, pairs in cases.items()}, cfg
        )

    out = {}
    for phase in ("rigid", "settled"):
        out[phase] = dict(
            mesh_nn=metric(phase, lambda v: v["mesh_nn"]),
            drive_tube_nn=metric(phase, lambda v: v["piece_nn"][1]),
            output_tube_nn=metric(phase, lambda v: v["piece_nn"][0]),
            drive_torque_magnitude=metric(phase, lambda v: abs(v["torque_pn_nm"][0])),
            output_torque_magnitude=metric(phase, lambda v: abs(v["torque_pn_nm"][1])),
        )
    return out


def row_fields(r, frames):
    pose = r["pose"]
    j = r["job"]
    p = frames[j["peak"]]
    line = dict(
        stage=pose["stage"],
        case=pose["case"],
        direction=pose["direction"],
        peak_source=pose["source"],
        design=j["index"],
        support=j["mode"],
        ps=p["ps"],
        alpha_rad=p["alpha"],
        beta_rad=p["beta"],
        excluded=" ".join(r["excluded"]),
        raw_min_ratio=min(z["ratio"] for z in r["initial"]["links"].values()),
    )
    if "solver" not in r:
        return line
    a, b = r["rigid"], r["settled"]
    solver = r["solver"]["solver"]
    detail = r["final"]["edges"]
    return dict(
        line,
        mesh_before_nn=a["mesh_nn"],
        mesh_after_nn=b["mesh_nn"],
        drive_tube_before_nn=a["piece_nn"][1],
        drive_tube_after_nn=b["piece_nn"][1],
        output_tube_before_nn=a["piece_nn"][0],
        output_tube_after_nn=b["piece_nn"][0],
        drive_torque_pn_nm=b["torque_pn_nm"][0],
        output_torque_pn_nm=b["torque_pn_nm"][1],
        drive_rim_deg=math.degrees(r["movement"]["rims"][0]["angle_rad"]),
        output_rim_deg=math.degrees(r["movement"]["rims"][1]["angle_rad"]),
        max_displacement_angstrom=r["movement"]["max_angstrom"],
        min_final_ratio=min(z["ratio"] for z in r["final"]["links"].values()),
        energy_drop_ev=solver["energy_drop_ev"],
        iterations=solver["iterations"],
        norm_ev_per_angstrom=solver["residual_fnorm_ev_a"],
        missing_edges=detail["lost"],
        extra_hh=detail["extra_hh"],
        extra_other=detail["extra_other"],
        extra_inner=detail["inner_extra"],
        other_components=detail["inter_piece"],
    )


def view(lines):
    complete = [line for line in lines if "mesh_after_nn" in line]
    good = [line for line in complete if not line["excluded"]]
    return dict(
        scheduled=len(lines),
        measured=len(complete),
        eligible=len(good),
        rejected=dict(sorted(Counter(z for row in lines for z in row["excluded"].split()).items())),
        all_metrics={
            name: stats([r[name] for r in complete])
            for name in (
                "norm_ev_per_angstrom",
                "missing_edges",
                "extra_hh",
                "extra_other",
                "extra_inner",
                "other_components",
            )
        },
        metrics={
            name: stats([r[name] for r in good])
            for name in (
                "mesh_before_nn",
                "mesh_after_nn",
                "drive_tube_after_nn",
                "output_tube_after_nn",
                "drive_rim_deg",
                "output_rim_deg",
                "max_displacement_angstrom",
                "min_final_ratio",
                "energy_drop_ev",
            )
        },
    )


def build():
    cfg, _, frames = relax.inputs()
    records = relax.archive(cfg, frames)["records"]
    rows = [item["row"] for item in records]
    lines = [row_fields(row, frames) for row in rows]
    header = list(dict.fromkeys(k for r in lines for k in r))
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    measured = [r for r in rows if "settled" in r]
    trials = [q for q in lines if q["stage"] == "testing"]
    cold = [q for q in lines if q["stage"] == "cold"]
    if len(trials) != 768 or len(cold) != 6:
        raise ValueError("Wrong cohort sizes")
    doc = dict(
        analysis=digest(Path(__file__)),
        archive=digest(relax.REPORT),
        all_poses=view(lines),
        checks=dict(
            max_lj_delta_nn=max(
                max(r[p]["lj_error_nn"].values()) for r in measured for p in ("rigid", "settled")
            ),
            max_force_delta_ev_a=max(r["solver"]["repeat"]["force_error_ev_a"] for r in measured),
            max_energy_delta_ev=max(r["solver"]["repeat"]["energy_error_ev"] for r in measured),
            max_imbalance_nn=max(
                r[p]["imbalance_nn"] for r in measured for p in ("rigid", "settled")
            ),
        ),
        installation_test=view(trials),
        cold=cold,
        supports={},
    )
    for mode in cfg["replay"]["supports"]:
        doc["supports"][mode] = dict(
            scheduled=view([q for q in trials if q["support"] == mode]),
            contrasts={
                name: matching(rows, cfg, mode, name) for name in ("matched", "own", "tube")
            },
        )
    return doc, table.getvalue().encode("utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc, table = build()
    out = DEST.with_suffix(".csv")
    if not a.verify and not out.exists():
        out.write_bytes(table)
    doc["table"] = digest(out)
    if not a.verify and not DEST.exists():
        atomic_json(DEST, doc)
    if out.read_bytes() != table or not relax.peaks.play.same(doc, relax.read(DEST)):
        raise ValueError("Changed report")
    score = doc["supports"]["anchors"]["contrasts"]["matched"]["settled"]["mesh_nn"]
    print(DEST, digest(DEST))
    print(
        "Complete installations",
        score["installations"],
        score.get("difference"),
        score.get("interval"),
    )
