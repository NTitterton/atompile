"""Portable compliance measurements with matched teeth, mass or interaction model.

Requires the trusted AtomPile Balanced Gears tables. No LAMMPS library or
third-party potential files are needed for reconstruction or grading.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from itertools import combinations
from statistics import median

import numpy as np

from . import balanced_rim as decision
from . import elastic_gears as e
from . import five_chains as five
from . import force_choices as forces
from . import gear_rims as rims
from . import regrow_results, rim_responses, tables, two_rims
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "balanced-gears"
FIELDS_STUDIES = ("forces", "pairs", "transfer")
PAIRS = tuple("".join(subset) for subset in combinations("ABCD", 2))
STUDIES = ("chains", "compact", *FIELDS_STUDIES)
COUNTS = dict(chains=30, compact=68, forces=35, pairs=30, transfer=46)
SHAPES = ("reference", "ring", "lighter", "thinner", "traded", "reinforced", "small")
RULES = ("compliance", "five-chains", "balanced-rim", "force-choices", "paired-chains", "two-rims")
PLANS = dict(
    chains="five-chains",
    compact="balanced-rim-plan",
    forces="force-choices-plan",
    pairs="paired-chains-plan",
    transfer="two-rims-plan",
)
FIELDS = forces.MODES
TOOTH = (963, 975)


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = e.guide.read()["editions"].get("balanced-gears", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Need a trusted Balanced Gears manifest")
    db = Snapshot(root, sha256=sha256)
    if (
        db.counts.get("rotors") != {"geometry": 3}
        or db.counts.get("edits") != {"geometry": 32}
        or db.counts.get("rules") != {"settings": len(RULES)}
        or db.counts.get("plans") != {"selection": len(PLANS)}
        or db.counts.get("attempts") != {"compact": 5741}
        or db.counts.get("launches") != {"compact": 768}
        or db.counts.get("drive") != {"compact": 1}
        or db.counts.get("trials") != COUNTS
        or set(db.counts.get("readings", {})) != set(COUNTS)
        or db.counts["readings"] != db.counts.get("states")
        or any(not 1 <= db.counts["readings"][k] <= n * 9 for k, n in COUNTS.items())
    ):
        raise ValueError("Different compliance inventory")
    return db


def inputs(db):
    def records(name, split, keys):
        items = list(rows(db, name, split))
        if [r["name"] for r in items] != list(keys):
            raise ValueError("Wrong protocol order")
        return {r["name"]: json.loads(r["record_json"]) for r in items}

    settings = records("rules", "settings", RULES)
    plans = records("plans", "selection", PLANS)
    if (
        tuple(settings["compliance"]["load_pN_nm"]) != e.CYCLE
        or tuple(plans["forces"]["order"][0]) != (FIELDS[0], SHAPES[0])
        or plans["forces"]["order"] != [[k, n] for k in FIELDS for n in SHAPES]
        or plans["forces"]["force_fields"] != settings["force-choices"]["force_fields"]
        or plans["pairs"]["order"] != [[k, n] for k in FIELDS for n in PAIRS]
        or set(plans["pairs"]["drawings"]) != set(PAIRS)
        or tuple(settings["paired-chains"]["choices"]) != PAIRS
        or any(
            plans["pairs"][k] != plans["forces"][k]
            for k in ("driver", "force_fields", "parameters", "library")
        )
        or settings["balanced-rim"]["follower"] != 975
        or len(plans["compact"]["finalists"]) != COUNTS["compact"]
        or len(plans["chains"]["finalists"]) != COUNTS["chains"]
    ):
        raise ValueError("Unexpected compliance plan")
    for label, item in plans["pairs"]["drawings"].items():
        mask = "".join(k if k in label else "-" for k in five.ORDER)
        if (
            item["mask"] != mask
            or plans["chains"]["masks"][mask] != item["carbon_sha256"]
            or item["mass_mDa"] != settings["paired-chains"]["mass_mDa"]
        ):
            raise ValueError("Inconsistent pair assignment")
    transfer = plans["transfer"]
    spec = settings["two-rims"]
    labels = list(transfer["drawings"])
    fixed = transfer["order"]
    if (
        len(labels) != 23
        or len(transfer["cuts"]) != 12
        or len(transfer["controls"]) != 17
        or set(transfer["stops"]) & set(labels)
        or transfer["stops"] != spec["geometry_stops"]
        or transfer["driver"] != plans["forces"]["driver"]
        or transfer["library"] != plans["forces"]["library"]
        or tuple(spec["conditions"]) != two_rims.FIELDS
        or set(labels) | set(transfer["stops"])
        != {f"{mask}.{body}" for body in transfer["cuts"] for mask in TOOTH}
        or len(fixed) != COUNTS["transfer"]
        or set(map(tuple, fixed)) != {(field, k) for field in two_rims.FIELDS for k in labels}
    ):
        raise ValueError("Changed two-rim inventory")
    for uid, v in transfer["drawings"].items():
        if (
            uid != f"{v['mask']}.{v['body']}"
            or v["carbon_sha256"] != five.r.stamp(transfer["cuts"][v["body"]])
            or v["balanced"]
            != (max(v["combined_A"], v["shaft_A"]) <= settings["balanced-rim"]["maximum_shift_A"])
        ):
            raise ValueError("Different balance assignment")
    return settings, plans


def subsets(plan):
    """Recover all 32 sets of carbon deletions including those rejected for imbalance."""
    start = plan["finalists"][plan["masks"]["-----"]]["body"]
    result = {}
    chains = [plan["chains"][key] for key in five.ORDER]
    for mask in five.masks():
        body = five.subset(start, chains, mask)
        uid = body["carbon_sha256"]
        if mask in plan["excluded"]:
            if uid in plan["finalists"]:
                raise ValueError("Excluded chain still measured")
        elif plan["masks"][mask] != uid or plan["finalists"][uid]["body"] != body:
            raise ValueError("Changed reinforcement")
        result[mask] = body
    return result


def deletion(row, alternatives):
    """Use carbon labels of the 963 reference even for the smaller tooth shape."""
    if row.get("mask") is not None:
        if (
            row.get("cut") is not None
            or row.get("fill") is not None
            or row["mask"] not in alternatives
        ):
            raise ValueError("Changed subset mask")
        ids = alternatives[row["mask"]]["body_carbons"]
    else:
        base = set(alternatives["ABCDE"]["body_carbons"])
        cuts = row["cut"]
        adding = row["fill"]
        if not 1 <= len(cuts) <= 3 or (adding and (len(cuts) != 1 or len(adding) != len(cuts[0]))):
            raise ValueError("Wrong change")
        remove = set()
        for cut in cuts:
            v = five.r.sites(cut, 2)
            if len(v) > five.r.MAX_LINKS or v & remove or v & base:
                raise ValueError("Changed chain removal")
            remove.update(v)
        put = five.r.sites(adding, 2) if adding else set()
        if not put <= base:
            raise ValueError("Restored missing deletion")
        ids = sorted((base - put) | remove)
    if five.r.stamp(ids) != row["carbon_sha256"]:
        raise ValueError("Wrong body fingerprint")
    return ids


def candidate(row, i):
    if row["index"] != i:
        raise ValueError("Nonconsecutive proposal index")
    item = dict(carbon_sha256=row["carbon_sha256"])
    if row["mask"] is not None:
        item.update(mask=row["mask"])
    else:
        item.update(cut=row["cut"], fill=row["fill"])
    fields = (
        "mass_mDa",
        "composition",
        "follower",
        "atoms",
        "shaft_A",
        "combined_A",
        "near_shaft",
        "interior_A",
        "spring_A2",
        "error",
    )
    if row["excluded"] is not None:
        if any(row[k] is not None for k in fields if k != "combined_A"):
            raise ValueError("Excluded edit has results")
        item.update(excluded=row["excluded"])
        if row["combined_A"] is not None:
            item.update(combined_A=row["combined_A"])
    else:
        item.update(drawing={k: row[k] for k in fields})
    return item


def inventory(attempts, plans):
    alternatives = subsets(plans["chains"])
    actual = []
    bodies = {}
    for i, r in enumerate(attempts):
        entry = candidate(r, i)
        ids = deletion(r, alternatives)
        uid = r["carbon_sha256"]
        if uid in plans["compact"]["finalists"] and bodies.setdefault(uid, ids) != ids:
            raise ValueError("Changed carbon list")
        actual.append(entry)
    original = plans["compact"]
    if five.r.fingerprint(actual) != original["edits"] or any(
        original[k] != v for k, v in decision.select(actual).items()
    ):
        raise ValueError("Wrong balanced-rim choices")
    if set(bodies) != set(original["finalists"]):
        raise ValueError("Missing selected edit")
    return bodies


def stamp(part):
    h = hashlib.sha256()
    for x, t in [(part.atoms.numbers, "<i2"), (part.atoms.xyz, "<f8"), (part.bonds, "<i8")]:
        h.update(np.ascontiguousarray(x, dtype=t).tobytes())
    return h.hexdigest()


class Stock:
    """Reuse the same interior edit on two differently numbered tooth drawings."""

    def __init__(self, stock, edits):
        data = list(stock)
        self.driver = rims.sector_tables.Stock.restore(data).driver
        self.original = rims.geo.original(data[1])
        adj = rims.carve.neighbors(self.original)
        expected = [v for v in rims.paths(self.original, adj) if v["mask"] in TOOTH]
        if list(edits) != expected:
            raise ValueError("Changed tooth rows")
        self.teeth = {}
        for mask in TOOTH:
            rows_ = tuple(v["removed_carbons"] for v in expected if v["mask"] == mask)
            key = rims.carve.TYPES[0]
            self.teeth[mask] = rims.carve.cut(self.original, adj, {key: rows_}, (key,))
        self.lattice = {k: rims.core.Body(v.part) for k, v in self.teeth.items()}

    @classmethod
    def read(cls, db):
        return cls(rows(db, "rotors", "geometry"), rows(db, "edits", "geometry"))

    def build(self, name, mask, ids):
        if mask not in self.teeth:
            raise ValueError("Unexpected tooth profile")
        ref = self.teeth[963]
        shape = self.teeth[mask]
        edit = None
        if ids:
            five.r.sites(ids)
            if ids[-1] >= len(ref.retained) or not np.all(ref.part.atoms.numbers[ids] == 6):
                raise ValueError("Interior edit did not identify carbon")
            translation = rims.transfer(shape, ref.retained[ids].tolist())
            edit = self.lattice[mask].build(translation)
        part = (edit or shape).part
        delta = rims.carve.centered(part.atoms)[1] - rims.carve.centered(self.original.atoms)[1]
        return rims.Drawing(
            name,
            rims.parts.Mesh(self.driver, part),
            rims.trace(shape, edit),
            float(np.linalg.norm(delta[:2])),
            0,
            (),
        )

    def drawing(self, r):
        ids = r["body_carbons"]
        if five.r.stamp(ids) != r["carbon_sha256"]:
            raise ValueError("Changed carbon identity")
        result = self.build(r["id"], r["mask"], ids)
        part = result.mesh.follower
        if (
            stamp(part) != r["follower"]
            or result.pair_mDa != r["pair_mDa"]
            or len(part.atoms) != r["sites"]
            or not math.isclose(2 * part.radius, r["diameter_A"], abs_tol=1e-9, rel_tol=0)
        ):
            raise ValueError("Different physical drawing")
        if r["study"] == "transfer":
            meta = json.loads(r["metadata_json"])
            center = rims.carve.centered(part.atoms)[1][:2]
            before = rims.carve.centered(self.teeth[r["mask"]].part.atoms)[1][:2]
            if (
                meta["intact_sha256"] != five.r.stamp(self.teeth[963].retained[ids].tolist())
                or meta["removed"] != len(ids)
                or not math.isclose(
                    meta["interior_A"],
                    float(np.linalg.norm(center - before)),
                    rel_tol=0,
                    abs_tol=1e-10,
                )
                or not math.isclose(
                    meta["combined_A"], result.total_shift_A, rel_tol=0, abs_tol=1e-10
                )
                or not math.isclose(
                    meta["shaft_A"], float(np.linalg.norm(center)), rel_tol=0, abs_tol=1e-10
                )
            ):
                raise ValueError("Changed transferred cut or mass center")
        return result


def trials(db, study):
    if study not in STUDIES:
        raise ValueError("Unknown experiment")
    offset = 0
    seen = set()
    for r in rows(db, "trials", study):
        k = r["id"]
        if (
            not k
            or k in seen
            or r["offset"] != offset
            or r["study"] != study
            or r["planned"] != 9
            or not 0 <= r["saved"] <= 9
            or (r["saved"] == 9) != (r["failure"] is None)
            or r["field"] not in FIELDS
            or r["mask"] not in TOOTH
            or (
                study not in FIELDS_STUDIES
                and (
                    k != r["carbon_sha256"]
                    or r["field"] != "original"
                    or r["mask"] != (963 if study == "chains" else 975)
                )
            )
        ):
            raise ValueError("Invalid load cycle")
        seen.add(k)
        offset += r["saved"]
        yield r
    if len(seen) != COUNTS[study] or offset != db.counts["readings"][study]:
        raise ValueError("Incomplete compliance trials")


def raw(trial, records):
    if trial["fixture"] != "rigid" or trial["arcs"] != []:
        raise ValueError("Expected a whole rim")
    scalar = e.inspect_readings(dict(trial, study="lighter"), records)
    return dict(failure=trial["failure"], readings=scalar)


def rankings(records):
    """Compare peaks among resolved cases. Passing still requires recovery."""
    usable = {}
    for field in FIELDS:
        rows = records[field]
        if set(rows) != set(PAIRS):
            raise ValueError("Need all equal-mass pairs")
        usable[field] = {
            k: v["peak_mdeg"] for k, v in rows.items() if v["grade"]["status"] != "unresolved"
        }
    a, b = (usable[name] for name in FIELDS[:2])
    common = sorted(a.keys() & b.keys())
    before = [list(k) for k in combinations(common, 2)]

    def differences(key):
        left, right = key
        return a[left] - a[right], b[left] - b[right]

    return dict(
        ranked={
            name: sorted(peaks, key=lambda k, data=peaks: (data[k], k))
            for name, peaks in usable.items()
        },
        comparable=common,
        pairs=len(before),
        reversals=[k for k in before if math.prod(differences(k)) < 0],
        ties=[k for k in before if 0 in differences(k)],
    )


def transfer_scores(cfg, plan, groups, calibration):
    """Use only the named larger controls to recover the published forecast."""
    rule = cfg["compliance"]
    previous = {
        name: forces.describe(rule, groups["original"]["963." + name]) for name in plan["cuts"]
    }
    forecast = two_rims.forecast(rule, cfg["two-rims"], plan["drawings"], previous, calibration)
    if forecast != plan["forecast"]:
        raise ValueError("Different forecast")
    return two_rims.score(rule, cfg["two-rims"], plan, groups)


def summaries(db, study):
    cfg, plans = inputs(db)
    plan = plans[study]
    grades = {}
    modes = two_rims.FIELDS if study == "transfer" else FIELDS
    groups = {field: {} for field in modes}
    for r in trials(db, study):
        t = raw(r, list(e.subset(db, "readings", r)))
        k = r["id"]
        q = regrow_results.assess(cfg["compliance"], t)
        if q != json.loads(r["result_json"]):
            raise ValueError("Different pass decision")
        grades[k] = q
        if study in FIELDS_STUDIES:
            field, name = k.split(".", 1)
            v = plan["drawings"][name]
            if study == "transfer":
                pin = plan["controls"].get(k)
            else:
                pin = v["control"] if field == "original" else None
            if (
                r["field"] != field
                or v["follower"] != r["follower"]
                or v["mass_mDa"] != r["pair_mDa"]
                or study == "pairs"
                and (r["carbon_sha256"] != v["carbon_sha256"] or r["mask"] != 963)
                or field not in modes
                or study == "transfer"
                and (
                    r["mask"] != v["mask"]
                    or r["sites"] != v["sites"]
                    or r["carbon_sha256"] != v["carbon_sha256"]
                    or r["body_carbons"] != plan["cuts"][v["body"]]
                    or json.loads(r["metadata_json"]) != dict(gear=name, **v)
                )
                or pin is not None
                and five.r.fingerprint(t) != pin
            ):
                raise ValueError("Different parameter comparison")
            groups[field][name] = t
        elif study == "chains":
            if plan["finalists"][k]["body"]["pair_mDa"] != r["pair_mDa"]:
                raise ValueError("Different chain mass")
        elif (
            plan["finalists"][k]["mass_mDa"] != r["pair_mDa"]
            or plan["finalists"][k]["follower"] != r["follower"]
        ):
            raise ValueError("Changed compact shape")
    if study == "transfer":
        return transfer_scores(cfg, plan, groups, summaries(db, "forces"))
    if study in FIELDS_STUDIES:
        scored = forces.score(cfg["compliance"], plan, groups)
        if study == "pairs":
            scored.update(
                primary="CD" in scored["leaders"]["both"]["qualifiers"],
                order=rankings(scored["drawings"]),
            )
        return scored
    if study == "chains":
        return five.scores(plan, grades)
    return decision.scores(cfg["balanced-rim"], plan, grades)


@dataclass(frozen=True)
class Point:
    trial: dict
    record: dict
    rotor: dict
    data: np.ndarray
    diagnostics: dict

    def ase(self):
        """Return potential-only forces and retain the chosen interaction name."""
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        item = Atoms(numbers=self.rotor["atomic_numbers"], positions=self.data[:, :3], pbc=False)
        item.set_masses(np.where(item.numbers == 1, 1.008, 12.011))
        item.new_array("site", np.arange(len(item), dtype=np.int32))
        x = self.rotor["positions_angstrom"]
        radii = np.hypot(x[:, 0], x[:, 1])
        item.new_array("hub", radii <= 10)
        item.new_array("rim", radii >= 40)
        item.info.update({k: self.trial[k] for k in ("id", "study", "field", "mask", "follower")})
        item.info.update({k: self.record[k] for k in ("index", "angle_mdeg", "torque_pN_nm")})
        item.calc = SinglePointCalculator(
            item, energy=self.record["energy_eV"], forces=self.data[:, 3:]
        )
        return item


def checked(trial, drawing, readings, states):
    part = drawing.mesh.follower
    if drawing.name != trial["id"] or stamp(part) != trial["follower"]:
        raise ValueError("Mismatched drawing")
    rotor = dict(
        id=trial["id"],
        atomic_numbers=part.atoms.numbers,
        positions_angstrom=part.atoms.xyz,
        bond_index=part.bonds,
        origin_sites=drawing.source,
    )
    raw(trial, readings)
    for v in e.checked(dict(trial, study="lighter"), rotor, readings, states):
        audit = json.loads(v.record["audit_json"])
        rim_responses.compare(v.diagnostics, audit)
        yield Point(trial, v.record, rotor, v.data, v.diagnostics)


def points(db, trial, *, stock=None):
    stock = stock or Stock.read(db)
    drawing = stock.drawing(trial)
    yield from checked(
        trial, drawing, list(e.subset(db, "readings", trial)), e.subset(db, "states", trial)
    )


def pairs(plans, grades):
    """Compare the two tip profiles without changing the follower's interior."""
    standard = plans["chains"]
    compact = plans["compact"]
    expected = {
        "chains": set(standard["finalists"]),
        "compact": set(compact["finalists"]),
    }
    if set(grades) != set(expected) or any(set(grades[k]) != v for k, v in expected.items()):
        raise ValueError("Incomplete paired sample")
    matches = {}
    for mask in five.masks():
        large = standard["masks"].get(mask)
        small = compact["controls"][mask]
        if not (large and small):
            continue
        if large != small:
            raise ValueError("Different interior deletions")
        uid = large
        a = standard["finalists"][uid]["body"]
        b = compact["finalists"][uid]
        saving = a["pair_mDa"] - b["mass_mDa"]
        if saving != 1_249_824 or a["carbon_sha256"] != uid:
            raise ValueError("Different tooth or body")
        x, y = [grades[k][uid] for k in ("chains", "compact")]
        statuses = [x["status"], y["status"]]
        if not all(k in regrow_results.STATES for k in statuses):
            raise ValueError("Unrecognized decision")
        differences = None
        if "unresolved" not in statuses:

            def measures(d):
                v = d["loaded_mdeg"]
                if len(v) != 4:
                    raise ValueError("Missing loaded displacement")
                values = [abs(decision.c.number(k)) for k in v]
                return [*values, max(values)]

            before, after = measures(x), measures(y)
            differences = [q - p for p, q in zip(before, after, strict=True)]
        matches[mask] = dict(
            carbon_sha256=uid,
            saved_mDa=saving,
            status=statuses,
            compact_minus_original_mdeg=differences,
        )
    unique = {r["carbon_sha256"] for r in matches.values()}
    if len(unique) != 28 or len(matches) != len(unique):
        raise ValueError("Changed matched set")
    valid = [
        r["compact_minus_original_mdeg"]
        for r in matches.values()
        if r["compact_minus_original_mdeg"] is not None
    ]
    peak = [v[-1] for v in valid]
    return dict(
        matched=len(matches),
        resolved=len(valid),
        status={
            k: {
                m: sum(row["status"] == [k, m] for row in matches.values())
                for m in regrow_results.STATES
            }
            for k in regrow_results.STATES
        },
        lower=sum(v < 0 for v in peak),
        tied=peak.count(0),
        higher=sum(v > 0 for v in peak),
        median_peak_mdeg=median(peak) if peak else None,
        maximum_abs_mdeg=max((abs(x) for v in valid for x in v[:4]), default=None),
        matches=matches,
    )


def compare(db):
    """Use only scalar records and selections. The fresh grades include interrupted cycles."""
    cfg, plans = inputs(db)
    grades = {}
    for study in ("chains", "compact"):
        grades[study] = {
            r["id"]: regrow_results.assess(
                cfg["compliance"], raw(r, list(e.subset(db, "readings", r)))
            )
            for r in trials(db, study)
        }
    return pairs(plans, grades)
