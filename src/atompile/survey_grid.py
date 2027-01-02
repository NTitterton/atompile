"""Advance each preselected search nominee only on a two-grid direct win."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import survey_contact as earlier
from . import third_grid as grid
from .fetch import digest

d, loads = grid.d, grid.loads
PIN = "8a78446c7a249c5285e2492cfe0c13cd2964729f2c51274c8985c7d68fd16d1a"
CFG = Path("configs/survey-grid.json")
PLAN = Path("reports/survey-grid-plan.json")
ENTRIES = {"full": "0000000000001001", "matched": "0000000100001000"}


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different survey extension")
    doc = json.loads(CFG.read_bytes())
    standard = grid.settings()
    if (
        doc["version"] != "survey-grid-1"
        or doc["reference"] != grid.REF
        or doc["entries"] != ENTRIES
        or tuple(ENTRIES) != earlier.ARMS
        or any(doc[k] != standard[k] for k in ("loads_pN_nm", "order", "starts", "step_ps"))
        or any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in doc["sources"].items())
    ):
        raise ValueError("Changed nominations, physics or comparison inputs")
    return doc


def selections(report):
    """Recompute the count and matched-work requirements for both prior entries."""
    base = report["control_profile"]
    if (
        report["reference"] != grid.REF
        or base["robust"] != 81
        or report["nominations"] != ENTRIES
        or set(report["joint"]) != set(ENTRIES)
        or set(report["evaluation"]) != set(ENTRIES)
        or sorted(report["profiles"]) != sorted(ENTRIES.values())
    ):
        raise ValueError("Missing survey or reference results")
    verdict = {}
    for role, w in ENTRIES.items():
        candidate = report["profiles"][w]
        scored = report["evaluation"][role]
        changes = {
            step: candidate["steps"][step]["robust"] - base["steps"][step]["robust"]
            for step in loads.PANELS
        }
        comparison = scored["versus_control"]
        r = grid.two.success(comparison, changes)
        if (
            scored["word"] != w
            or scored["direct"] != candidate["robust"]
            or comparison["current"] != candidate["robust"]
            or comparison["previous"] != base["robust"]
            or r["intersection_change"] != candidate["robust"] - base["robust"]
            or any(x is not None and not math.isfinite(x) for x in r["uniform_change"].values())
            or d.encode(scored["joint"]) != d.encode(r)
            or report["joint"][role] is not r["both"]
        ):
            raise ValueError("Different counts or delivery verdict")
        verdict[role] = dict(drawing=w, direct=candidate["robust"], **r)
    return verdict


def launches(verdict):
    """These drawings are distinct from every historical Brake Steps case."""
    if set(verdict) != set(ENTRIES) or any(
        verdict[k]["drawing"] != w or type(verdict[k]["both"]) is not bool
        for k, w in ENTRIES.items()
    ):
        raise ValueError("Incomplete or substituted selection")
    selected = sorted(q["drawing"] for q in verdict.values() if q["both"])
    if set(selected) & set(grid.earlier.bt.NAMES.values()):
        raise ValueError("Recheck overlapping launches")
    return [k for k in grid.jobs(sorted([grid.REF, *selected]), {}) if k[0] != grid.REF]


def plan(report, pin):
    cfg = settings()
    if (
        not d.fingerprint(pin)
        or report["version"] != "survey-contact-1"
        or report["finalists"] != cfg["sources"][str(earlier.survey.REPORT)]
        or report["protocol"] != earlier.survey.PIN
        or report["prior"] != cfg["sources"][str(grid.two.OUT)]
        or report["recorded"] != 2560
        or report["repeated"] != 2560
    ):
        raise ValueError("Incomplete direct measurements")
    verdict = selections(report)
    jobs = launches(verdict)
    return dict(
        version=cfg["version"],
        protocol=PIN,
        survey=pin,
        method=digest(Path(__file__)),
        entries=verdict,
        order=d.stamp(jobs),
        launches=len(jobs),
        uniform=640 if jobs else 0,
        additional_passes=2 if jobs else 0,
        qualified={k: None if r["both"] else False for k, r in verdict.items()},
        primary=None if jobs else False,
    )
