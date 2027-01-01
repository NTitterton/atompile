"""Compare five equally light drawings on signed static loads and cold starts."""

from __future__ import annotations

import json
import math
import re
from itertools import product
from pathlib import Path

from . import common_drive as drive
from . import four_cuts as cut
from . import miss_results as tests
from .fetch import digest

CONFIG = Path("configs/light-drive.json")
PIN = "6f899c257ceb905fbd01bd4be25f854d9f9870e730d374992090c79920290798"
PANELS = {
    "cuts": ("all-cuts", "all_cuts", "all-cuts-ranks", 83, 83),
    "restored": ("restored-paths", "restore_loads", "restored-paths-choices", 12, 12),
    "paired": ("support-forces", "support_forces", "support-choices", 16, 16),
    "bridges": ("two-bridges", "bridge_forces", "bridge-choices", 1, 10),
    "evolved": ("evolving-paths", "evolved_loads", "evolving-roots", 1, 24),
}
ROOT = Path("reports")
MASS = 121_998_151
MOUNT = 9
ARM = "chosen"
LIMIT = 42_000_000
SIGNS = tests.p.LABELS


def read(path, pin, maximum=LIMIT):
    if (
        not isinstance(pin, str)
        or re.fullmatch("[0-9a-f]{64}", pin) is None
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > maximum
        or digest(path) != pin
    ):
        raise ValueError("Unknown source or digest for " + str(path))
    return json.loads(path.read_bytes())


def settings():
    cfg = read(CONFIG, PIN, 16_384)
    for name, pin in cfg["sources"].items():
        if Path(name).is_symlink() or digest(Path(name)) != pin:
            raise ValueError("Different launch or static source " + name)
    chair = cfg["launch"]
    mounts = source(cfg, "common-drive-mounts")
    if (
        cfg["panels"] != list(PANELS)
        or cfg["limits"]
        != dict(mass_mDa=MASS, torque_pN_nm=cut.TORQUE, range_mdeg=[20, 40], signs=list(SIGNS))
        or cut.GROUPS["four"][-1] != MASS
        or chair["parent"] != drive.TARGET
        or cut.START != drive.TARGET
        or chair["positions"] != len(drive.POSITIONS)
        or chair["windows"] != drive.base.WINDOWS
        or chair["ps"] != drive.base.TIME
        or chair["steps_fs"] != [float(v.removesuffix("fs")) for v in drive.STEPS]
        or chair["mount"] != MOUNT
        or chair["arm"] != ARM
        or mounts["selection"][drive.TARGET] != MOUNT
        or mounts["protocol"] != drive.PIN
        or drive.location(drive.TARGET, ARM, mounts["selection"]) != (80.5, -5.75, "every2", 3)
        or len(drive.POSITIONS) != 16
        or len(drive.DIRECTIONS) != 2
        or len(drive.STEPS) != 2
    ):
        raise ValueError("Different study conditions")
    return cfg


def source(cfg, name):
    path = ROOT / (name + ".json")
    return read(path, cfg["sources"][path.as_posix()])


def static(name, carbon, row):
    """Recompute every signed verdict. Retain even an invalid or stopped load."""
    why = tests.labels(row)
    if (
        not isinstance(carbon, str)
        or not re.fullmatch(r"[0-9a-f]{64}", carbon)
        or not isinstance(name, str)
        or not re.fullmatch("[a-z0-9-]{1,90}", name)
        or name in drive.NAMES
        or type(row["mass_mDa"]) is not int
        or row["mass_mDa"] != MASS
        or row["nominal_pN_nm"] != 1070
        or type(row["passed"]) is not bool
        or type(row["returned"]) is not int
        or type(row["successes"]) is not int
    ):
        raise ValueError("Different drawing, mass or torque")
    angles = [
        row["directions"][k]["along_mdeg"] if row["directions"][k]["valid"] else None for k in SIGNS
    ]
    margin = min(min(v - 20, 40 - v) for v in angles) if row["valid"] == 8 else None
    return dict(
        name=name,
        carbon_sha256=carbon,
        successes=row["successes"],
        valid=row["valid"],
        returned=row["returned"],
        passed=row["passed"],
        minimum_margin_mdeg=margin,
        along_mdeg=angles,
        signs=why,
    )


def order(item):
    margin = item["minimum_margin_mdeg"]
    if (margin is None) != (item["valid"] < 8) or margin is not None and not math.isfinite(margin):
        raise ValueError("Expected a margin only for eight resolved angles")
    return (
        -item["successes"],
        -item["returned"],
        -item["valid"],
        0 if margin is None else -margin,
        item["carbon_sha256"],
    )


def rank(panel, rows):
    a, b = PANELS[panel][-2:]
    if (
        not a <= len(rows) <= b
        or len({x["carbon_sha256"] for x in rows}) != len(rows)
        or len({x["name"] for x in rows}) != len(rows)
    ):
        raise ValueError("Wrong number of distinct static measurements")
    return sorted(rows, key=order)


def four(cfg):
    """Rebuild the site lists from the original paths, including the eleven old nominations."""
    prior = source(cfg, "trim-exchange")["drawings"][cut.START]
    sheet = source(cfg, "four-cuts-list")
    catalog = source(cfg, "all-cuts-ranks")
    allowed = {}
    for key, job in catalog["jobs"].items():
        if job["group"] != "four":
            continue
        ids = cut.sites(prior, sheet["features"]["chains"], job["paths"])
        if cut.edge.stamp(ids) != job["carbon_sha256"] or len(job["paths"]) != 4:
            raise ValueError("Different four-cut geometry")
        allowed[key] = dict(job, removed=ids, mass_mDa=MASS)
    if len(allowed) != 83:
        raise ValueError("Incomplete four-cut inventory")
    return allowed, catalog


def drawings(panel, report, cfg):
    """Restrict every panel to its entire 121,998.151 Da static cohort."""
    main, runner, prior, *_ = PANELS[panel]
    expected = cfg["sources"]
    proof = expected[str(ROOT / (prior + ".json"))]
    if (
        report["version"] != main + "-1"
        or report["protocol"]
        != expected[
            {
                "cuts": "configs/all-cuts.json",
                "restored": "configs/restored-paths.json",
                "paired": "configs/paired-supports.json",
                "bridges": "configs/two-bridges.json",
                "evolved": "configs/evolving-paths.json",
            }[panel]
        ]
        or report["runner"] != expected[f"scripts/workshop/{runner}.py"]
        or not 0 < report["states"] == report["repeated"]
    ):
        raise ValueError("Wrong or incomplete force comparison")
    if panel == "cuts":
        bodies, catalog = four(cfg)
        old = source(cfg, "four-cuts")
        if (
            report["ranks"] != proof
            or report["original"] != expected["reports/four-cuts.json"]
            or report["catalog"] != catalog["plan"]
            or report["nominations"] != catalog["picks"]
            or set(report["results"]) != set(catalog["jobs"])
            or sorted(report["reused"]) != sorted(old["results"])
            or any(report["results"][k] != v for k, v in old["results"].items())
        ):
            raise ValueError("Different cut inventory or control")
    else:
        if (
            report["nominal_pN_nm"] != 1070
            or set(report["drawings"]) != set(report["results"])
            or set(report["jobs"]) != set(report["results"])
        ):
            raise ValueError("Different bodies or incomplete force comparison")
        if panel != "evolved" and report["choices"] != proof:
            raise ValueError("Changed nominations")
        bodies = {}
        for k, x in report["drawings"].items():
            if (
                x["mass_mDa"] != report["results"][k]["mass_mDa"]
                or x["name"] != k
                or x["carbon_sha256"] != report["jobs"][k]["carbon_sha256"]
            ):
                raise ValueError("Mismatched drawing")
            if panel == "bridges" and report["jobs"][k]["level"] != 24:
                if x["mass_mDa"] == MASS:
                    raise ValueError("Wrong carbon level")
                continue
            bodies[k] = x
    if set(bodies) != {k for k, v in report["results"].items() if v["mass_mDa"] == MASS}:
        raise ValueError("Missing or extra mass-qualified wheel")
    for x in bodies.values():
        if x["mass_mDa"] != MASS or cut.edge.stamp(x["removed"]) != x["carbon_sha256"]:
            raise ValueError("Different removed sites or mass")
    return bodies


def shortlist(panel, pin):
    cfg = settings()
    path = ROOT / (PANELS[panel][0] + ".json")
    doc = read(path, pin)
    raw = path.with_suffix(".json.gz")
    if raw.is_symlink() or digest(raw) != doc["raw"]:
        raise ValueError("Different force archive")
    bodies = drawings(panel, doc, cfg)
    rows = rank(
        panel, [static(k, x["carbon_sha256"], doc["results"][k]) for k, x in bodies.items()]
    )
    top = rows[0]
    return dict(
        version=cfg["version"],
        protocol=PIN,
        panel=panel,
        source=pin,
        archive=doc["raw"],
        mass_mDa=MASS,
        signs=list(SIGNS),
        order=rows,
        selected=top["name"],
        drawing=bodies[top["name"]],
    )


def layout(name):
    return tuple(product((name,), (ARM,), drive.POSITIONS, drive.STEPS))


def paired(name, data):
    if set(data) != {(*key, d) for key in layout(name) for d in drive.DIRECTIONS}:
        raise ValueError("Expected exactly 64 trajectories per wheel")
    return {
        (ARM, j, d): {s: data[name, ARM, j, s, d] for s in drive.STEPS}
        for j, d in product(drive.POSITIONS, drive.DIRECTIONS)
    }


def result(slot, data):
    choice = slot["order"][0]
    name = slot["selected"]
    if name != choice["name"] or rank(slot["panel"], slot["order"]) != slot["order"]:
        raise ValueError("Different drive nomination")
    summary = drive.aggregate(paired(name, data), MASS)
    joint = choice["passed"] and summary["passing"] == 32
    steps = sum(g["steps"] for g in data.values())
    extra = sum(g["controller_steps"] for g in data.values())
    if not 0 <= steps <= drive.LIMITS[1] // 16 or not 0 <= extra <= min(
        steps, drive.EXTRA[1] // 12
    ):
        raise ValueError("Exceeded one wheel's integration budget")
    return dict(
        drawing=name,
        carbon_sha256=choice["carbon_sha256"],
        static=choice["successes"],
        motion=summary,
        joint_pass=joint,
        floor_pN_nm=summary["accepted"]["minimum_torque_pN_nm"] if joint else None,
        steps=steps,
        controller_steps=extra,
    )


def compare(rows):
    if set(rows) != set(PANELS) or len({row["carbon_sha256"] for row in rows.values()}) != len(
        PANELS
    ):
        raise ValueError("Missing or repeated nominee")
    valid = {}
    for key, t in rows.items():
        scores = t["motion"]
        passes = t["static"] == 8 and scores["passing"] == 32
        floor = scores["accepted"]["minimum_torque_pN_nm"] if passes else None
        if (
            scores["attempts"] != 32
            or t["joint_pass"] is not passes
            or t["floor_pN_nm"] != floor
            or passes
            and (not math.isfinite(floor) or floor <= 0)
        ):
            raise ValueError("Invalid joint verdict")
        if passes:
            valid[key] = floor
    best = max(valid.values(), default=None)
    return dict(
        primary=bool(valid),
        qualified=sorted(valid),
        best_floor_pN_nm=best,
        winners=sorted(k for k, v in valid.items() if v == best),
        results=rows,
    )
