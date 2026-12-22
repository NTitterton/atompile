"""Pair the signed launches without treating traces or heat preparations as replicates."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import statistics
from pathlib import Path

import launch_audit as audit

from atompile.fetch import atomic_json, digest

REPORT = Path("reports/bevel-launch.json")
TABLE = REPORT.with_suffix(".csv")
COMMON = (
    "speed_gap",
    "speed_gap_max",
    "command_gap",
    "drive_progress",
    "output_progress",
    "drive_rim_progress",
    "output_rim_progress",
    "drive_twist_max_teeth",
    "output_twist_max_teeth",
    "mesh_peak_nn",
    "mesh_mean_peak_nn",
    "input_ev",
    "load_ev",
    "load_vs_ideal",
    "absolute_residual_ev",
    "clipped_high",
    "clipped_low",
    "full_changes",
)


def average(rows):
    return {k: statistics.fmean(r[k] for r in rows) for k in COMMON}


def compare(left, right):
    return {k: left[k] - right[k] for k in COMMON}


def summarize(cfg, raw):
    rows = []
    heats = []
    audit_rows = []
    for r in raw["rigid"]:
        rows.append(dict(mode="rigid", program=r["program"], load=r["load"], **r["summary"]))
    for name, run in raw["runs"].items():
        j = run["job"]
        if run["steps"] != j["blocks"] * j["count"] or len(run["frames"]) != 1 + j["blocks"]:
            raise ValueError("Incomplete frames or trace")
        if j["program"] == -1:
            heats.append(dict(run=name, **run["summary"]))
        else:
            rows.append(
                dict(mode=j["preparation"], program=j["program"], load=j["load"], **run["summary"])
            )
        for frame in run["frames"]:
            audit_rows.append(dict(run=name, **frame))
    modes = ["rigid"] + [s["name"] for s in cfg["setups"]]
    programs = [p["id"] for p in cfg["programs"]]
    loads = cfg["duty"]["load_pn_nm"]
    index = {(r["mode"], r["program"], r["load"]): r for r in rows}
    if (
        set(index) != set(itertools.product(modes, programs, loads))
        or len(index) != len(rows)
        or any(r["reading_count"] != 18 for r in rows)
        or len(heats) != 6
    ):
        raise ValueError("Incomplete control panel")
    mean = {}
    for mode in modes:
        mean[mode] = {str(i): average([index[mode, i, load] for load in loads]) for i in programs}
    contrasts = {}
    for mode in modes:
        pairs = [(59, 40), (59, 14), (41, 40), (59, 58), (58, 40), (59, 41)]
        contrasts[mode] = {
            f"{i}-{j}": compare(mean[mode][str(i)], mean[mode][str(j)]) for i, j in pairs
        }
    refinement = {
        k: max(
            abs(index["refined", i, load][k] - index["coarse", i, load][k])
            for i, load in itertools.product(programs, loads)
        )
        for k in COMMON
    }
    changes = {}
    for name in ("lost", "inter_piece", "inner_extra", "extra_other", "extra_hh"):
        changes[name] = dict(
            frames=sum(bool(f[name]) for f in audit_rows), maximum=max(f[name] for f in audit_rows)
        )
    flags = [
        dict(
            run=f["run"],
            block=f["block"],
            warnings=f["exclusions"],
            pair_error_nn=f["max_pair_error_nn"],
        )
        for f in audit_rows
        if f["exclusions"] or f["max_pair_error_nn"] > 1e-5
    ]
    sanity = dict(
        steps=sum(run["steps"] for run in raw["runs"].values()),
        frames=len(audit_rows),
        contacts=changes,
        min_mesh_ratio=min(f["mesh_ratio"] for f in audit_rows),
        min_ratio=min(f["min_ratio"] for f in audit_rows),
        smallest_opposite_gap_angstrom=min(f["opposite_gap"] for f in audit_rows),
        largest_imbalance_nn=max(r["max_imbalance_nn"] for r in raw["runs"].values()),
        max_pair_error_nn=max(f["max_pair_error_nn"] for f in audit_rows),
        flags=flags,
        max_reload_energy_ev=max(f["again"][0] for f in audit_rows if f["again"]),
        max_reload_force_ev_a=max(f["again"][1] for f in audit_rows if f["again"]),
    )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    result = dict(
        protocol=raw["plan"]["protocol"],
        run=raw["tag"],
        checks=sanity,
        heating=heats,
        by_sign=rows,
        mean=mean,
        difference=contrasts,
        max_refinement_change=refinement,
    )
    return result, out.getvalue().encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cfg = audit.experiment.settings()
    result, raw = summarize(cfg, audit.read())
    if not args.verify and not TABLE.exists():
        TABLE.write_bytes(raw)
    if TABLE.read_bytes() != raw:
        raise ValueError("CSV is out of date")
    result.update(archive=digest(audit.ARCHIVE), table=digest(TABLE))
    if not args.verify and not REPORT.exists():
        atomic_json(REPORT, result)
    if audit.experiment.read(REPORT) != result:
        raise ValueError("Inconsistent launch report")
    print(digest(REPORT), result["checks"]["frames"], "frames")
    print({i: row["speed_gap"] for i, row in result["mean"]["refined"].items()})


if __name__ == "__main__":
    main()
