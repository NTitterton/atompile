"""Transfer four interiors through the intact H16 drawing to every smallest rim."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import five_loads as f

c = f.c
rows = f.rows
CONFIG = Path("configs/small-rim.json")
PIN = "dcfc87a8e792172150839413464c05bd3286d50950a5ba6e3614ed0162f42648"
PLAN = Path("reports/small-rim-plan.json")
CYCLES = Path("reports/small-rim-elastic.json")
TRACES = Path("reports/small-rim-elastic.json.gz")
AUDIT = Path("reports/small-rim-audit.json")
TEST = Path("reports/small-rim-drives.json")
LAUNCHES = Path("reports/small-rim-drives.json.gz")
RESULTS = Path("reports/small-rim.json")
CAD = Path("reports/shape-budget.json")
BODIES = Path("reports/body-search.json")
LIGHTER = Path("reports/lighter-gears.json")
RELAXED = Path("reports/lighter-response.json")
EARLIER = Path("reports/compliance.json")


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different size brief")
    cfg = read(CONFIG)
    common = f.settings()
    if (
        any(digest(Path(key)) != val for key, val in cfg["inputs"].items())
        or any(
            cfg[key] != common[key]
            for key in ("span_A", "axial_A", "register", "pitch_ps", "pitches", "supply_cap_eV")
        )
        or list(common["panels"].values()) != [x / 1000 for x in cfg["steps_fs"]]
        or cfg["mass_limits_percent"] != common["mass_percent"]
        or cfg["load_pN_nm"] != common["previous_load_pN_nm"]
        or common["previous"][:2] != cfg["bodies"][:2]
    ):
        raise ValueError("Changed reference or service conditions")
    return cfg


def outside(part, radius):
    x = part.atoms.xyz
    use = c.radii(x) >= radius
    return part.atoms.numbers[use].tobytes(), x[use].tobytes()


def minimum():
    """Check the reported lower bound against all canonical H16 cuts."""
    cfg = settings()
    docs = read(CAD)
    data = docs["rotors"]["H16"]
    if [x["mask"] for x in data] != list(rows.inventory("H16").masks) or len(data) != 187:
        raise ValueError("Different tooth inventory")
    raw = []
    for entry in data:
        part = rows.variant("H16", entry["mask"]).part
        diameter = part.radius * 2
        if round(diameter, 8) != entry["diameter_A"] or c.mass(part.atoms) != entry["mass_mDa"]:
            raise ValueError("Different cut geometry")
        raw.append(diameter)
    smallest = min(raw)
    masks = [q["mask"] for q, d in zip(data, raw, strict=True) if d == smallest]
    if (
        masks != cfg["minimum_masks"]
        or round(smallest, 8) != cfg["diameter_A"]
        or masks != [q["mask"] for q in data if q["diameter_A"] == cfg["diameter_A"]]
    ):
        raise ValueError("Different diameter minimizers")
    return dict(diameter_A=smallest, minimum=masks, shapes=len(raw), distinct=len(set(raw)))


def deletion_ids():
    """Lists of deleted carbon indices in the 963 follower before any body edit."""
    _, body = c.stock()
    report = read(BODIES)
    old = report["ring"]
    ids = body.project([c.Slot(*x) for x in old["slots"]])
    if c.stamp(ids) != old["carbon_sha256"]:
        raise ValueError("Changed regular cut")
    sets = {"reference": np.array([], dtype=np.int64), "ring": ids}
    doc = read(LIGHTER)
    measured = read(RELAXED)
    for level in ("60", "50"):
        entry = doc["selection"]["240317"]["refresh"]["choices"][level]
        new = np.asarray(entry["removed_carbon_ids"])
        name = "240317-refresh-" + str(entry["proposal"])
        if c.stamp(new) != measured["drawings"][name]["carbon_sha256"]:
            raise ValueError("Different light body")
        sets[name] = new
    if list(sets) != settings()["bodies"]:
        raise ValueError("Different four bodies")
    return sets


def to_original(source, ids):
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "ui"
        or np.any(ids >= len(source.retained))
        or np.any(ids < 0)
        or not np.array_equal(ids, np.unique(ids))
        or not np.all(source.part.atoms.numbers[ids] == 6)
    ):
        raise ValueError("Expected retained carbon sites only")
    return source.retained[ids]


def in_part(item, original):
    """Indices after the tooth cut depend on which original sites were removed."""
    kept = item.retained
    ids = np.searchsorted(kept, original)
    if (
        not np.all(np.diff(kept) > 0)
        or np.any(ids == len(kept))
        or not np.array_equal(to_original(item, ids), original)
    ):
        raise ValueError("Not a shared set of sites")
    return ids


def verify_common(reference, item, body):
    _, base = c.stock()
    a = reference.retained[base.sites]
    b = item.retained[body.sites]

    # Every site and bond with both ends inside 40 A survives the change
    # in teeth. Compare in intact-site coordinates, before cutting the body.
    def inside(variant):
        sites = variant.retained
        edges = variant.part.bonds
        mask = c.radii(variant.part.atoms.xyz) < 40
        if mask[len(sites) :].any():
            raise ValueError("New tooth cap inside free body")
        links = edges[mask[edges].all(1)]
        return sites[mask[: len(sites)]], sites[links]

    if (
        len(a) != 3100
        or not np.array_equal(a, b)
        or not np.array_equal(base.xyz[base.sites], body.xyz[body.sites])
        or not all(
            np.array_equal(i, j) for i, j in zip(inside(reference), inside(item), strict=True)
        )
    ):
        raise ValueError("Changed interior topology")


@dataclass(frozen=True)
class Rig:
    name: str
    machine: f.parts.Mesh
    span: float

    @property
    def vector(self):
        cfg = settings()
        return ["S8", self.name, self.span, cfg["axial_A"], cfg["register"]]

    def assembly(self):
        return self.machine, f.tandem.Mount(*self.vector[2:])


def spans(mask):
    cfg = settings()
    ref = cfg["reference_mask"]
    if mask not in [ref, *cfg["minimum_masks"]]:
        raise ValueError("Not a scheduled rim")
    result = {"fixed": cfg["span_A"]}
    if mask != ref:
        change = rows.variant("H16", ref).part.radius - rows.variant("H16", mask).part.radius
        result["closer"] = cfg["span_A"] - change
        if change <= 0:
            raise ValueError("Expected smaller radius")
    return result


def record(mask, body, name, source, ids, driver, reference):
    intact = to_original(reference, ids)
    where = in_part(source, intact)
    candidate = body.build(where) if len(where) else None
    part = candidate.part if candidate else body.base
    if (
        not np.array_equal(body.xyz[where], reference.part.atoms.xyz[ids])
        or outside(part, 32) != outside(body.base, 32)
        or part.radius != body.base.radius
    ):
        raise ValueError("Body change outside permitted domain")
    cfg = settings()
    key = f"{mask}.{name}"
    if mask == cfg["reference_mask"]:
        expected = (
            read(f.DRAWINGS)["drawings"][name]
            if name in ("reference", "ring")
            else read(RELAXED)["drawings"][name]
        )
        if ("follower" in expected and f.signature(part) != expected["follower"]) or c.mass(
            driver.atoms
        ) + c.mass(part.atoms) != expected.get("mass_mDa", expected.get("pair_mDa")):
            raise ValueError("Different control geometry")
    else:
        part = replace(part, key="H16.small." + key)
    assembly = f.parts.Mesh(driver, part)
    rigs = {k: Rig(name, assembly, d) for k, d in spans(mask).items()}
    docs = {k: f.describe(r) for k, r in rigs.items()}
    fixed = docs["fixed"]
    if min(v.span for v in rigs.values()) - driver.radius - 32 <= 10.2:
        raise ValueError("The body edit could contact the driver")
    weights = read(f.DRAWINGS)["drawings"]["reference"]["mass_mDa"]
    scale = cfg["mass_limits_percent"]
    desc = dict(
        **fixed,
        mask=mask,
        deleted_carbon_ids_963=ids.tolist(),
        deleted_intact_ids=intact.tolist(),
        deleted_carbon_ids=where.tolist(),
        new_tooth_caps=len(source.caps),
        new_body_caps=len(candidate.caps) if candidate else 0,
        mass_limits=[v for v in scale if fixed["mass_mDa"] * 100 <= v * weights],
        body_saving_mDa=c.mass(body.base.atoms) - c.mass(part.atoms),
        mounts={k: dict(span_A=r.span, envelope_A=docs[k]["envelope_A"]) for k, r in rigs.items()},
    )
    return key, rigs, desc


@lru_cache(maxsize=1)
def fleet():
    cfg = settings()
    base = rows.variant("H16", cfg["reference_mask"])
    driver = rows.variant("S8", cfg["driver_mask"]).part
    maps = deletion_ids()
    rigs, docs = {}, {}
    for mask in (cfg["reference_mask"], *cfg["minimum_masks"]):
        variant = rows.variant("H16", mask)
        body = c.Body(variant.part)
        verify_common(base, variant, body)
        for name, ids in maps.items():
            key, r, d = record(mask, body, name, variant, ids, driver, base)
            if d["body_saving_mDa"] != docs.get(f"963.{name}", d)["body_saving_mDa"]:
                raise ValueError("A different mass was removed")
            rigs[key] = r
            docs[key] = d
    if len(docs) != 40 or len({v["follower"] for v in docs.values()}) != 40:
        raise ValueError("Unexpected repeated rotor")
    return rigs, docs


def plan():
    bound = minimum()
    rigs, docs = fleet()
    count = sum(map(len, rigs.values()))
    if count != 76 or any(
        d["diameters_A"][1] != bound["diameter_A"] for d in docs.values() if d["mask"] != 963
    ):
        raise ValueError("Wrong collection")
    source = {
        m.__name__: digest(Path(m.__file__))
        for m in (c, c.carve, f, rows, f.parts, f.tandem, f.torque)
    }
    return dict(
        version="small-rim-plan-v1",
        protocol=PIN,
        source={**source, __name__: digest(Path(__file__))},
        bound=bound,
        drawings=docs,
        pairs=len(docs),
        mountings=count,
        launches=count * 128,
        prior_launches=256,
        new_cycles=36,
        prior_cycles=4,
    )


def sealed(pin):
    if digest(PLAN) != pin or c.encode(plan()) != c.encode(read(PLAN)):
        raise ValueError("Freeze and check the lineup first")
    return read(PLAN)
