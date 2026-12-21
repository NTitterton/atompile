"""Check a Drive Cycles package without the original trajectories or a compiled simulator."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import robust_turns as rt
from check_release import verify_files
from robust_results import ARMS, PHASES, delivery, reasons

from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint as prompt_id
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.surface import AXIAL, CLOCKS, LOW
from nanollm.gears.tournament import fingerprint


def rows(source, table):
    for batch in source.batches(table, "train"):
        yield from batch.to_pylist()


def requested(cfg, brief, code, phase, case):
    """Rebuild the requested geometry and motion using the grid definition only."""
    mesh = brief.mesh
    if (
        mesh not in rt.GEARS["train"]
        or phase not in PHASES
        or case not in cfg["cases"]
        or phase == "short"
        and case != "nominal"
    ):
        raise ValueError("Wrong split or motion")
    c = cfg["cases"][case]
    x, y, k = brief.point(code)
    span = round(float(LOW[mesh]) + x * (0.15 if mesh == "P6-P6" else 0.25), 4)
    a, b = (int(name[1:]) for name in mesh.split("-"))
    short = phase == "short"
    return rt.Setup(
        mesh,
        span + c.get("span_delta", 0.0),
        float(AXIAL[y]) + c.get("axial_delta", 0.0),
        int(CLOCKS[k]),
        float(c.get("pitch_ps", brief.pitch)),
        float(c.get("load_multiplier", 1.0) * brief.load),
        c.get("cold", False),
        c.get("scale", 1.0),
        2 if short else math.lcm(a, b),
        0.02 if short else cfg["dt_ps"][PHASES.index(phase) - 1],
    )


def check_request(row):
    brief = rt.MovingBrief(**json.loads(row["details"]))
    if (
        row["id"] != prompt_id(row["prompt"])
        or brief.mesh != row["mesh"]
        or brief.support != row["support_nn"]
        or brief.goal != row["goal"]
        or row["robust_short_passes"] != 36
        or not 1 <= row["nominal_short_passes"] <= 36
        or row["strict_contrast"] != (row["nominal_short_passes"] < 36)
        or row["same_code"] != (row[ARMS[0]] == row[ARMS[1]])
        or row["same_code"]
        and row["strict_contrast"]
    ):
        raise ValueError("Changed prompt, regime or feasibility mask")
    return brief


def measured(motion, settings):
    if motion["status"] == "unseated":
        setup = dict(
            mesh=settings.mesh,
            span_angstrom=settings.span,
            axial_angstrom=settings.axial,
            clock=settings.clock,
            load_pn_nm=settings.load,
            pitch_ps=settings.pitch,
            dt_ps=settings.dt,
            cold_start=settings.cold,
            sigma_multiplier=settings.scale,
            requested_pitches=settings.pitches,
        )
        if any(motion[k] != v for k, v in setup.items()) or any(
            v is not None
            for k, v in motion.items()
            if k not in {*setup, "reason", "status", "steps", "token"}
        ):
            raise ValueError("Unseated trajectory contains measurements")
        return {k: motion[k] for k in ("status", "reason", "steps")}
    if motion["mesh"] != settings.mesh or motion["reason"] is not None:
        raise ValueError("Motion belongs to a different request")
    return {k: v for k, v in motion.items() if k not in ("token", "reason")}


def grade(cfg, brief, request, record, motion):
    key = record["teacher"]
    code = record["code"]
    if key not in ARMS or request[key] != code or request["id"] != record["id"]:
        raise ValueError("Action mismatch")
    settings = requested(cfg, brief, code, record["phase"], record["condition"])
    if settings.token != record["token"] or motion["token"] != settings.token:
        raise ValueError("Mismatched trajectory settings")
    raw = measured(motion, settings)
    row = dict(raw, **{k: record[k] for k in ("admissible", "utility", "accurate")})
    follower = int(brief.mesh.split("-")[1][1:])
    verify_trial(
        row,
        settings.move(),
        settings.trial(),
        settings.mode(),
        asdict(brief),
        follower_teeth=follower,
    )
    if reasons(row, brief.support) != record["failed"] or delivery(row) != record["delivery"]:
        raise ValueError("Wrong accounting for a failed trial")
    if record["phase"] == "short" and not record["admissible"]:
        raise ValueError("Nominal placement failed calibration")
    return raw


def unique(items, field):
    found = {}
    for r in items:
        if r[field] in found:
            raise ValueError("Duplicate row identifier")
        found[r[field]] = r
    return found


def check(source):
    cfg = json.loads((source.root / "provenance/protocol.json").read_bytes())
    report = json.loads((source.root / "provenance/results.json").read_bytes())
    motions = unique(rows(source, "motions"), "token")
    requests = unique(rows(source, "requests"), "id")
    meta = report["plan"]
    if (
        cfg != json.loads(rt.CFG.read_bytes())
        or fingerprint(cfg) != meta["config"]
        or tuple(cfg["contrast"]) != ARMS
        or len(requests) != meta["requests"]
        or fingerprint(sorted(motions)) != meta["cases"]
    ):
        raise ValueError("Unexpected inputs")
    seen = {}
    panels = defaultdict(dict)
    briefs = {i: check_request(r) for i, r in requests.items()}
    for g in rows(source, "grades"):
        i = g["id"]
        token = g["token"]
        k = g["teacher"], g["phase"], g["condition"]
        if k in panels[i]:
            raise ValueError("Duplicate grade")
        raw = grade(cfg, briefs[i], requests[i], g, motions[token])
        if seen.setdefault(token, raw) != raw:
            raise ValueError("Changed physical measurement")
        panels[i][k] = g
    if (
        seen.keys() != motions.keys()
        or panels.keys() != requests.keys()
        or fingerprint(seen) != report["physical"]["sha256"]
        or sum(m["steps"] for m in motions.values()) != report["physical"]["steps"]
    ):
        raise ValueError("Incomplete physical measurements")
    cases = list(cfg["cases"])
    accum = Counter()
    stats = Counter()
    for i, r in requests.items():
        if len(panels[i]) != len(ARMS) * (1 + 2 * len(cases)):
            raise ValueError("Missing complete-cycle grade")
        for phase in PHASES[1:]:
            for arm in ARMS:
                values = [panels[i][arm, phase, k] for k in cases]
                name = arm.removesuffix("_target")
                n = sum(t["admissible"] for t in values)
                value = math.fsum(g["delivery"] for g in values) / len(values)
                if not math.isclose(value, r[name + "_" + phase], abs_tol=1e-12):
                    raise ValueError("Incorrect per-request delivery")
                accum[phase, name] += value
                stats[phase, name, "passes"] += n
                stats[phase, name, "all"] += int(n == len(cases))
    for phase in PHASES[1:]:
        d = report[phase]["all"]
        for label in ("robust", "nominal"):
            if (
                stats[phase, label, "passes"] != d["overall"][label]["passed"]
                or stats[phase, label, "all"] != d["pass_every"][label]
                or not math.isclose(
                    accum[phase, label] / len(requests),
                    d["overall"][label]["unconditional_delivery"],
                    abs_tol=1e-12,
                )
            ):
                raise ValueError("Overall trial counts or work differ")
        diff = (accum[phase, "robust"] - accum[phase, "nominal"]) / len(requests)
        if not math.isclose(diff, d["overall"]["difference"], abs_tol=1e-12):
            raise ValueError("Different primary contrast")
    return dict(
        sha256=source.sha256,
        requests=len(requests),
        motions=len(seen),
        grades=sum(map(len, panels.values())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    verify_files(a.snapshot, expected_sha256=a.sha256)
    print(check(Snapshot(a.snapshot, sha256=a.sha256)))
