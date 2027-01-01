"""Compare eight signed loads on 126 gears and matched starts on seven pairs.

Three stock parts cover all assemblies, including the intact control.
Each carbon selection is applied to the same stock. Preserve all launch failures.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from . import cut_recipe as recipe
from . import light_drive as rule
from . import shaft_trials as shaft

d, joined = rule.drive, shaft.joined
parts = recipe.parts
encode, rows = shaft.encode, joined.rows
NAME = "light-machines"
ROOT = joined.root(NAME)
CONTROLS = (d.TARGET, d.BASE)
PANELS = tuple(rule.PANELS)
STATIC = dict(zip(PANELS, (83, 12, 16, 5, 10), strict=True))
N = sum(STATIC.values())
NAMES = PANELS + CONTROLS
DRIVES = 64 * len(NAMES)
SPLIT = "confirmation"
PLANS = dict(
    protocol="rules-light-drive",
    recipe="cut-recipe",
    **shaft.PLANS,
    **{k + "_loads": rule.PANELS[k][0] for k in PANELS},
    **{k + "_pick": "light-drive-" + k + "-choice" for k in PANELS},
    **{k + "_run": "light-drive-" + k for k in PANELS},
    index="light-drive-panels",
    result="light-drive",
)
SIZES = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=3),
    candidates=dict(geometry=N),
    loads=dict(static=N * 8),
    finalists=dict(geometry=len(NAMES)),
    starts={SPLIT: DRIVES},
    trials={SPLIT: DRIVES},
    signals={SPLIT: DRIVES},
    intervals={SPLIT: 3 * DRIVES},
    matched={SPLIT: DRIVES // 2},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Light Machines digest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != SIZES:
        raise ValueError("Different Light Machines inventory")
    return db


def require(docs, pins):
    if (
        set(docs) != set(PLANS)
        or set(pins) != set(PLANS)
        or not all(joined.valid(h) for h in pins.values())
    ):
        raise ValueError("Different Light Machines sources")
    shaft.require(docs, pins)
    config = docs["protocol"]
    baseline = docs["confirmation"]
    index, report = docs["index"], docs["result"]
    if (
        pins["protocol"] != rule.PIN
        or pins["recipe"] != recipe.PIN
        or config["panels"] != list(PANELS)
        or config["sources"]["reports/common-drive-mounts.json"] != pins["calibration"]
        or index["protocol"] != rule.PIN
        or index["baseline"] != pins["confirmation"]
        or report["protocol"] != rule.PIN
        or report["version"] != config["version"]
        or report["inputs"] != pins["index"]
        or set(index["panels"]) != set(PANELS)
        or baseline["selection"][d.TARGET] != rule.MOUNT
        or set(report["controls"]) != set(CONTROLS)
        or set(report["comparisons"]) != set(PANELS)
    ):
        raise ValueError("Broken comparison chain")
    for n in CONTROLS:
        desc = baseline["drawings"][n]
        if report["controls"][n] != dict(
            mass_mDa=desc["mass_mDa"],
            mount=baseline["selection"][n],
            score=baseline["scores"]["nominal"][n],
        ):
            raise ValueError("Different nominal control")
    for k in PANELS:
        panel(index, report, docs, pins, k)
    return docs


def panel(index, report, docs, pins, k):
    force, pick, run = (docs[k + v] for v in ("_loads", "_pick", "_run"))
    ref = index["panels"][k]
    name = pick["selected"]
    meta = run["drawing"]
    if (
        ref
        != dict(
            source=pins[k + "_loads"],
            choice=pins[k + "_pick"],
            report=pins[k + "_run"],
            archive=run["archive"],
            entries=STATIC[k],
        )
        or force["version"] != rule.PANELS[k][0] + "-1"
        or force["repeated"] != force["states"]
        or not force["states"]
        or force["raw"] != pick["archive"]
        or not joined.valid(force["raw"])
        or not joined.valid(run["payload"])
        or not joined.valid(run["archive"])
        or any(
            v["version"] != report["version"]
            or v["panel"] != k
            or v["protocol"] != rule.PIN
            or v["source"] != ref["source"]
            for v in (pick, run)
        )
        or run["choice"] != ref["choice"]
        or pick["mass_mDa"] != rule.MASS
        or pick["signs"] != list(rule.SIGNS)
        or len(pick["order"]) != STATIC[k]
        or name != pick["order"][0]["name"]
        or name != meta["name"]
        or name in d.NAMES
        or meta["carbon_sha256"] != pick["order"][0]["carbon_sha256"]
        or meta["mass_mDa"] != rule.MASS
        or run["attempts"] != 64
        or run["repeated"] != 64
        or (run["span_A"], run["axial_A"], run["control"], run["windows"])
        != (80.5, -5.75, "every2", 3)
        or run["result"] != report["decision"]["results"][k]
        or set(report["comparisons"][k]) != set(CONTROLS)
    ):
        raise ValueError("Mismatched force, selection or motion at " + k)


def plans(db):
    return require(*joined.documents(db, PLANS))


def static_rows(force, pick):
    k = pick["panel"]
    results = {n: v for n, v in force["results"].items() if v["mass_mDa"] == rule.MASS}
    rank = pick["order"]
    if len(results) != STATIC[k] or set(results) != {v["name"] for v in rank}:
        raise ValueError("Incomplete mass cohort")
    grades = [
        rule.static(info["name"], info["carbon_sha256"], results[info["name"]]) for info in rank
    ]
    if rule.rank(k, grades) != rank or rank[0]["name"] != pick["selected"]:
        raise ValueError("Different signed ranking")
    for i, item in enumerate(rank):
        name = item["name"]
        row = results[name]
        for j, sign in enumerate(rule.SIGNS):
            v = row["directions"][sign]
            yield dict(
                panel=k,
                drawing=name,
                sign=sign,
                selected=i == 0,
                torque_pN_nm=v["load"],
                resolved=v["valid"],
                returned=v["returns"],
                passed=v["passed"],
                result=item["signs"][j],
                angle_mdeg=item["along_mdeg"][j],
                realized_pN_nm=v["actual_pN_nm"] if v["valid"] else None,
            )


def removed(lab, force, k, n):
    if k == "cuts":
        return lab.removed(n)
    row = force["drawings"][n]
    if row["name"] != n or row["carbon_sha256"] != force["jobs"][n]["carbon_sha256"]:
        raise ValueError("Different force drawing")
    return row["removed"]


def candidate(lab, force, pick, rank):
    k = pick["panel"]
    item = pick["order"][rank]
    n = item["name"]
    gone = removed(lab, force, k, n)
    if (
        len(gone) != len(lab.base) + 24
        or gone != sorted(set(gone))
        or rule.cut.edge.stamp(gone) != item["carbon_sha256"]
        or rank == 0
        and gone != pick["drawing"]["removed"]
    ):
        raise ValueError("Different carbon selection")
    part, _ = parts.remove(lab.stock, np.asarray(gone, dtype=np.int64))
    sha = part.signature()
    ref = lab.references[n] if k == "cuts" else force["drawings"][n]["follower"]
    if sha != ref or lab.driver.mass_mDa + part.mass_mDa != rule.MASS:
        raise ValueError("Changed wheel, cap order or mass")
    return dict(
        panel=k,
        drawing=n,
        rank=rank + 1,
        selected=rank == 0,
        mass_mDa=rule.MASS,
        carbon_sha256=item["carbon_sha256"],
        follower_sha256=sha,
        removed=gone,
        successes=item["successes"],
        valid=item["valid"],
        returns=item["returned"],
        passed=item["passed"],
        margin_mdeg=item["minimum_margin_mdeg"],
    )


def candidates(lab, docs):
    for k in PANELS:
        for i in range(STATIC[k]):
            yield candidate(lab, docs[k + "_loads"], docs[k + "_pick"], i)


def loads(docs):
    for k in PANELS:
        yield from static_rows(docs[k + "_loads"], docs[k + "_pick"])


def polar(part):
    return float(
        np.dot(np.where(part.numbers == 6, 12.011, 1.008), np.sum(part.xyz[:, :2] ** 2, axis=1))
    )


@dataclass(frozen=True)
class MachineSet:
    """Atom arrays use local coordinates. Bond indices begin at zero in each part."""

    lab: recipe.Library
    intact: parts.Structure
    cohort: dict

    def follower(self, n):
        if n == d.TARGET:
            return self.lab.follower(n)
        if n == d.BASE:
            return self.intact
        row = self.cohort[n]
        wheel, _ = parts.remove(self.lab.stock, np.asarray(row["removed"], dtype=np.int64))
        if (
            wheel.signature() != row["follower_sha256"]
            or wheel.mass_mDa + self.lab.driver.mass_mDa != rule.MASS
        ):
            raise ValueError("Different candidate")
        return wheel

    def pair(self, n):
        return self.lab.driver, self.follower(n)

    def release(self, start, trial):
        """Locate all atoms at the measured release. Unseated starts give None."""
        if start["id"] != trial["id"]:
            raise ValueError("Different trial ID")
        name = start["drawing"]

        def as_body(x):
            return shaft.bodies.Body(
                x.numbers, x.xyz, x.bonds, (x.numbers == 6) & (np.hypot(*x.xyz[:, :2].T) <= 10)
            )

        r = json.loads(trial["release_json"])
        shaft.seat(r)
        return shaft.assembly(
            {"S8": as_body(self.lab.driver), name: as_body(self.follower(name))}, start, r
        )


def stock(db, docs):
    library = recipe.from_tables(db, docs["recipe"])
    rows_ = list(rows(db, "rotors", "geometry"))
    originals = [parts.Structure.read(v) for v in rows_ if v["gear"] == d.BASE]
    if (
        len(rows_) != 3
        or len(originals) != 1
        or originals[0].signature() != parts.H16
        or any(parts.Structure.read(v).signature() != v["sha256"] for v in rows_)
    ):
        raise ValueError("Different stock rotors")
    return library, originals[0]


def library(db, docs=None):
    if docs is None:
        docs = plans(db)
    lab, intact = stock(db, docs)
    recorded = {}
    for row, fresh in zip(rows(db, "candidates", "geometry"), candidates(lab, docs), strict=True):
        if row != fresh or row["drawing"] in recorded or row["drawing"] in d.NAMES:
            raise ValueError("Changed or repeated candidate")
        recorded[row["drawing"]] = row
    if len(recorded) != N:
        raise ValueError("Incomplete candidate table")
    return MachineSet(lab, intact, recorded)


def installed(docs):
    for k in PANELS:
        yield k, docs[k + "_run"]["drawing"], rule.MOUNT
    for k in CONTROLS:
        yield k, docs["confirmation"]["drawings"][k], docs["confirmation"]["selection"][k]


def finalists(db, docs):
    seen = set()
    for k, item, mount in installed(docs):
        n = item["name"]
        driver, part = db.pair(n)
        if (
            part.signature() != item["follower"]
            or item["follower"] in seen
            or driver.signature() != item["driver"]
            or item["driver_atoms"] != len(driver.numbers)
            or len(part.numbers) != item["follower_atoms"]
            or not math.isclose(polar(part), item["moment_Da_A2"], rel_tol=1e-12)
            or driver.mass_mDa + part.mass_mDa != item["mass_mDa"]
        ):
            raise ValueError("Different physical launch pair")
        seen.add(item["follower"])
        span, shift = d.MOUNTS[mount]
        yield dict(
            panel=k,
            drawing=n,
            control=k in CONTROLS,
            placement=mount,
            span_A=span,
            axial_A=shift,
            mass_mDa=item["mass_mDa"],
            driver=item["driver"],
            follower=item["follower"],
            follower_atoms=item["follower_atoms"],
            driver_diameter_A=item["diameters_A"][0],
            follower_diameter_A=item["diameters_A"][1],
            moment_Da_A2=item["moment_Da_A2"],
        )
