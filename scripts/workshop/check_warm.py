"""Audit warm-rim branch records, recheck each endpoint, and reproduce the grade."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import warm_rim as score
from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.lammps import Simulator
from nanollm.workshop import warm_starts as prep
from nanollm.workshop import warm_steps as s

if __package__:
    from .body_twist import contacts
else:
    from body_twist import contacts


def remeasure(gear, engine, row, raw, check):
    b = gear.fixture
    q, v, f = s.endpoint(row, b, raw)
    x = b.place(q)
    u, force = engine.compute(x)
    error = abs(u - row["samples"][-1][2])
    delta = float(np.max(np.abs(force - f)))
    if max(error, delta) > 2e-6:
        raise ValueError("Cannot reproduce the endpoint forces")
    # Check all the atoms, including the rigid sites, in Cartesian coordinates.
    xyz = np.frombuffer(raw, dtype="<f8").reshape(-1, 9)
    velocities = xyz[:, 3:6]
    kinetic = float(0.5 * np.sum(b.atomic[:, None] * velocities**2))
    torque = float(np.sum(np.cross(x, f)[b.rim, 2]))
    if (
        abs(kinetic - b.kinetic(v)) > 1e-9
        or abs(torque - row["samples"][-1][4]) > 1e-8
        or np.max(np.abs(x[b.hub] - b.x0[b.hub])) > 1e-12
        or velocities[b.hub].any()
    ):
        raise ValueError("Invalid atom velocities or moment")
    return dict(
        energy_error_eV=error,
        force_error_eV_A=delta,
        contacts=check(gear.part.atoms.numbers, x, gear.part.bonds),
    )


def check(cfg, plan, root, starts, sim, library):
    cases = []
    diagnostics = []
    wanted = set()
    total_bytes = 0
    for i, definition in enumerate(plan["fixtures"]):
        gear = prep.recover(cfg, i, starts)
        if any(definition[k] != v for k, v in gear.meta.items()):
            raise ValueError("Altered body")
        with gear.engine(sim, library) as engine:
            if engine.version != plan["engine"]:
                raise ValueError("Different force version")
            for job in plan["cases"]:
                if job["stream"] != i:
                    continue
                arms = {}
                q, v, _ = s.startup(cfg, job, gear.fixture)
                for name in s.phases(cfg, job):
                    files = s.locations(root, "measure", job, name)
                    row, raw = s.reread(*files)
                    copies = s.locations(root, "repeat", job, name)
                    again, binary = s.reread(*copies)
                    if (s.encode(row), raw) != (s.encode(again), binary):
                        raise ValueError("Independent repeat does not match")
                    if row["start"] != s.m.checksum(q, v):
                        raise ValueError("Start mismatch")
                    wanted.update([files[0], copies[0]])
                    arms[name] = row
                    if row["stop"] is not None:
                        if name == "heat":
                            break
                        continue
                    wanted.update([files[1], copies[1]])
                    total_bytes += len(raw)
                    proof = remeasure(gear, engine, row, raw, contacts)
                    diagnostics.append(dict(case=job["id"], branch=name, **proof))
                    if name == "heat":
                        q, v, _ = s.endpoint(row, gear.fixture, raw)
                case = dict(job=job, arms=arms)
                score.one_case(cfg, job, definition, case)
                cases.append(case)
                print("verified", job["id"], len(diagnostics), flush=True)
    paths = set()
    for stage in ("measure", "repeat"):
        for f in (root / stage).rglob("*"):
            if f.is_symlink():
                raise ValueError("Unexpected link")
            if f.is_file():
                paths.add(f)
    if wanted != paths:
        raise ValueError("Bad saved file set")
    by_id = {r["job"]["id"]: r for r in cases}
    ordered = [by_id[j["id"]] for j in plan["cases"]]
    checks = dict(
        matched_files=len(wanted) // 2,
        endpoint_bytes=total_bytes,
        endpoints=len(diagnostics),
        readings=diagnostics,
    )
    return ordered, checks


def source():
    return {
        p.as_posix(): digest(p)
        for p in (
            Path("src/atompile/warm_rim.py"),
            Path("scripts/workshop/body_twist.py"),
            Path("scripts/workshop/check_warm.py"),
        )
    }


def summarize(cfg, plan, cases, proof, sha, seal):
    result = score.report(cfg, plan, cases)
    scheduled = sum(len(row["arms"]) for row in cases)
    if (
        proof["endpoints"] != len(proof["readings"])
        or scheduled + proof["endpoints"] != proof["matched_files"]
        or [(r["case"], r["branch"]) for r in proof["readings"]]
        != [
            (r["job"]["id"], k)
            for g in plan["fixtures"]
            for r in cases
            if r["job"]["gear"] == g["name"]
            for k in s.phases(cfg, r["job"])
            if k in r["arms"] and r["arms"][k]["stop"] is None
        ]
    ):
        raise ValueError("Incorrect audit coverage")
    contacts = [r["contacts"] for r in proof["readings"]]
    return dict(
        version="warm-readings-1",
        plan=seal,
        samples=sha,
        source=source(),
        audit=hashlib.sha256(s.encode(proof)).hexdigest(),
        endpoints=proof["endpoints"],
        max_energy_error_eV=max((r["energy_error_eV"] for r in proof["readings"]), default=None),
        max_force_error_eV_A=max((r["force_error_eV_A"] for r in proof["readings"]), default=None),
        endpoints_with_lost_or_inner=sum(bool(r["lost_bonds"] or r["inner"]) for r in contacts),
        **result,
    )


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("stage", choices=("record", "verify", "score"))
    q.add_argument("--inventory", type=Path, default=Path("reports/warm-rim-plan.json"))
    q.add_argument("--sha256", required=True)
    q.add_argument("--root", type=Path, default=Path("runs/warm-rim"))
    q.add_argument("--starts", type=Path)
    q.add_argument("--library", type=Path, default=stationary.SHARED)
    q.add_argument("--out", type=Path, default=Path("reports"))
    q.add_argument("--reserve-gb", type=float, default=10)
    a = q.parse_args()
    recording = a.stage == "record"
    audit = a.out / "warm-rim-audit.json"
    sample = a.out / "warm-rim-samples.jsonl.gz"
    report = a.out / "warm-rim.json"
    if recording and any(f.exists() or f.is_symlink() for f in (audit, sample, report)):
        q.error("Use new report paths")
    if a.stage == "score":
        cfg, plan = s.validated(a.inventory, a.sha256)
        ref = json.loads(report.read_bytes())
        proof = json.loads(audit.read_bytes())
        cases = score.load_cases(sample, ref["samples"])
    else:
        if a.starts is None:
            q.error("Specify the initial states")
        cfg, plan = s.validated(a.inventory, a.sha256, a.library)
        if (a.root / "plan.sha256").read_text() != a.sha256 + "\n":
            q.error("Directory belongs to a different plan")
        cases, proof = check(cfg, plan, a.root, a.starts, Simulator.local(), a.library)
        if recording:
            a.out.mkdir(parents=True, exist_ok=True)
            s.require_space(a.out, a.reserve_gb, 8_000_000)
            s.exact(sample, gzip.compress(b"".join(map(s.encode, cases)), mtime=0))
            s.exact(audit, (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode())
        if cases != score.load_cases(sample, digest(sample)) or proof != json.loads(
            audit.read_bytes()
        ):
            raise ValueError("Changed traces or evidence")
    out = summarize(cfg, plan, cases, proof, digest(sample), a.sha256)
    if recording:
        s.exact(report, (json.dumps(out, indent=2, allow_nan=False) + "\n").encode())
    if json.loads(report.read_bytes()) != out:
        raise ValueError("Changed grade")
    print(digest(report), out["completed_steps"], out["interrupted"], out["endpoints"])


if __name__ == "__main__":
    main()
