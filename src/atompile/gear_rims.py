"""Build any indexed rim from the two stock rotors and the public edit tables.

All site references in the design instructions are on the intact H16,
before both edits. An added hydrogen carries the original pair of carbon
sites (kept, removed), in that order. No CAD checkout or simulator required.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from nanollm.gears import carve, parts
from nanollm.workshop import body_cuts as core

from . import gear_states, guide, sector_tables, tables, tooth_motion
from . import rebuild_geometry as geo
from . import tooth_patterns as search
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "gear-rims"
MASKS = (451, 707, 835, 899)
REDUCED = (204, 460, 461, 716, 718, 972, 973, 974, 975)
STANDARD = 963
BODY = "240317-refresh-296"
BODIES = ("reference", "ring", BODY, "240317-refresh-434")
REFERENCE = "mask963"


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("gear-rims", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Expected trusted Gear Rims manifest digest")
    db = Snapshot(root, sha256=sha256)
    for k, counts in (
        ("rotors", {"geometry": 3}),
        ("edits", {"geometry": 224}),
        ("layouts", {"size": 40, "mixed": 21}),
        ("parts", {"geometry": 60}),
        ("costs", {"mixed": 256}),
        ("trials", {"size": 40}),
        ("tasks", {"size": 1, "mixed": 1}),
        ("launches", {"size": 9728, "mixed": 2560}),
        ("equilibria", {"mixed": 53760}),
    ):
        if db.counts.get(k) != counts:
            raise ValueError("Different task inventory")
    if (
        db.counts["cycles"] != db.counts["states"]
        or not 36 <= db.counts["states"].get("size", 0) <= 360
    ):
        raise ValueError("Missing force frames")
    return db


def instructions(name):
    if type(name) is not str or len(name) != 16 or any(x not in "0123" for x in name):
        raise ValueError("Expected sixteen base-four digits")
    return tuple(MASKS[int(x)] for x in name)


def paths(rotor, graph):
    library = carve.identify(rotor, *graph)
    for mask in (*REDUCED, STANDARD, *MASKS):
        recipe = [k for j, k in enumerate(carve.TYPES) if mask & (1 << j)]
        for i in range(16):
            ids = sorted({int(r) for k in recipe for r in library[k][i]})
            yield dict(mask=mask, index=i, removed_carbons=ids)


def transfer(part, ids):
    """Translate intact-body carbon labels into a tooth-edited drawing."""
    if (
        not isinstance(ids, list)
        or ids != sorted(set(ids))
        or any(type(i) is not int or not 0 <= i < geo.SIZES["H16"] for i in ids)
    ):
        raise ValueError("Invalid interior list")
    where = np.searchsorted(part.retained, ids)
    if (
        np.any(where >= len(part.retained))
        or part.retained[where].tolist() != ids
        or not np.all(part.part.atoms.numbers[where] == 6)
    ):
        raise ValueError("Interior sites were lost or were not carbons")
    return where


def trace(tooth, edit):
    """One three-column identity per final site, including both cap generations."""
    origin = geo.indices(tooth)
    if edit is None:
        return origin
    links = origin[edit.caps, 0]
    if (links < 0).any():
        raise ValueError("Body cuts may not use a tooth cap as an original carbon")
    extra = np.column_stack((np.full(len(links), -1, dtype=int), links))
    return np.vstack((origin[edit.retained], extra))


@dataclass(frozen=True)
class Drawing:
    name: str
    mesh: parts.Mesh
    source: np.ndarray
    total_shift_A: float
    starts: int
    mounts: tuple[tuple[str, float], ...]

    @property
    def pair_mDa(self):
        return core.mass(self.mesh.driver.atoms) + core.mass(self.mesh.follower.atoms)

    def positions(self, turn, lag=0.0, span=81.5):
        """Fixed shafts at a specified angle, in units of tooth pitches and Å."""
        if not all(math.isfinite(v) for v in (turn, lag, span)) or span <= 0:
            raise ValueError("Invalid pose")
        return self.mesh.place(self.mesh.poses(turn, 5 + lag, span, -5.75))

    def check(self, part):
        b = self.mesh.follower
        numbers = np.asarray(part["atomic_numbers"])
        positions = np.asarray(part["positions_angstrom"])
        if (
            not np.array_equal(numbers, b.atoms.numbers)
            or positions.shape != b.atoms.xyz.shape
            or not np.allclose(positions, b.atoms.xyz, rtol=0, atol=2e-11)
            or not np.array_equal(part["bond_index"], b.bonds)
            or not np.array_equal(part["origin_sites"], self.source)
        ):
            raise ValueError("Different reconstructed sites or bonds")

    def launch(self, row):
        """Initial atom positions, velocities and edges for one actual seated start."""
        j = row["opening"]
        start, _, clock = tooth_motion.indices(j)
        if (
            self.name != row["body"]
            or row["driver_start"] != start
            or row["clock"] != clock
            or row["pitch_ps"] != 42
            or row["pitches"] != 16
            or row["scale"] != 1
            or row["start"] not in tooth_motion.STARTS
            or row["drive"] not in tooth_motion.DRIVES
            or row["cold"] is not row["start"].startswith("cold")
            or row["load_pn_nm"] != (-925 if row["start"].endswith("reverse") else 925)
            or row["axial_angstrom"] != -5.75
            or j >= self.starts
            or (row["mount"], row["span_angstrom"]) not in self.mounts
        ):
            raise ValueError("Invalid indexed launch")
        phase = geo.seated(row)
        a, b = self.mesh.driver, self.mesh.follower
        x = a.placed(start * a.period)
        y = b.placed(math.pi + b.period * (clock + 0.5) + b.period * phase)
        w = 0.0 if row["cold"] else math.copysign(a.period / 42, row["load_pn_nm"])
        return dict(
            atomic_numbers=np.r_[x.numbers, y.numbers],
            positions_angstrom=np.vstack((x.xyz, y.xyz + [row["span_angstrom"], 0, -5.75])),
            velocities_angstrom_ps=np.vstack((geo.velocity(w, x.xyz), geo.velocity(-w / 2, y.xyz))),
            bond_index=np.vstack((a.bonds, b.bonds + len(x))),
            component=np.repeat(np.array(["S8", self.name]), [len(x), len(y)]),
            site=np.r_[np.arange(len(x)), np.arange(len(y))],
        )


class Rims:
    """Index the released starting gears, tooth cuts and shared interior programs."""

    def __init__(self, stock, edits, layouts):
        stock = list(stock)
        known = sector_tables.Stock.restore(stock)
        self.driver = known.driver
        self.radius = known.lattice.base.radius
        self.original = geo.original(stock[1])
        self.graph = carve.neighbors(self.original)
        expected = list(paths(self.original, self.graph))
        if list(edits) != expected:
            raise ValueError("Changed tooth site map")
        self.sites = {(r["mask"], r["index"]): r["removed_carbons"] for r in expected}
        self.layouts = {}
        self.bodies = {}
        for r in layouts:
            name = r["id"]
            body = r["core"]
            ids = r["interior"]
            if (
                not isinstance(name, str)
                or name in self.layouts
                or len(r["masks"]) != 16
                or body not in BODIES
                or self.bodies.setdefault(body, ids) != ids
                or (body == "reference") != (len(ids) == 0)
                or type(r["pair_mDa"]) is not int
                or r["pair_mDa"] <= 0
            ):
                raise ValueError("Missing or inconsistent interior")
            if r["study"] == "size":
                mask = r["masks"][0]
                program = (mask,) * 16
                if mask not in (STANDARD, *REDUCED) or name != f"{mask}.{body}":
                    raise ValueError("Unexpected size control")
            elif r["study"] == "mixed" and body == BODY:
                program = (STANDARD,) * 16 if name == REFERENCE else instructions(name)
            else:
                raise ValueError("Unknown layout")
            if r["masks"] != list(program) or any(type(k) is not int for k in program):
                raise ValueError("Different tooth assignments")
            mounts = {k["name"]: k["span_A"] for k in r["mounts"]}
            smaller = r["masks"][0] in REDUCED
            expected = {"fixed": 81.5}
            if smaller:
                expected["closer"] = 81.5 - (self.radius - r["diameter_A"] / 2)
            if (
                len(mounts) != len(r["mounts"])
                or set(expected) != set(mounts)
                or any(
                    not math.isclose(span, mounts[k], abs_tol=1e-11, rel_tol=0)
                    for k, span in expected.items()
                )
            ):
                raise ValueError("Unexpected shaft spacing")
            self.layouts[name] = r
        if (
            set(self.bodies) != set(BODIES)
            or len(self.layouts) != 61
            or REFERENCE not in self.layouts
            or "963." + BODY not in self.layouts
            or sum(r["study"] == "size" for r in self.layouts.values()) != 40
            or self.layouts[REFERENCE]["follower"] != self.layouts["963." + BODY]["follower"]
            or len({k["follower"] for k in self.layouts.values()}) != 60
        ):
            raise ValueError("Incomplete panel or missing common control")

    @classmethod
    def read(cls, db):
        return cls(
            rows(db, "rotors", "geometry"),
            rows(db, "edits", "geometry"),
            (r for tag in ("size", "mixed") for r in rows(db, "layouts", tag)),
        )

    def _shape(self, name, program, body):
        groups = tuple(self.sites[mask, i] for i, mask in enumerate(program))
        key = carve.TYPES[0]
        tooth = carve.cut(self.original, self.graph, {key: groups}, (key,))
        ids = self.bodies[body]
        edit = core.Body(tooth.part).build(transfer(tooth, ids)) if ids else None
        follower = (edit or tooth).part
        offset = carve.centered(follower.atoms)[1] - carve.centered(self.original.atoms)[1]
        row = self.layouts.get(name)
        allowed = (
            (("fixed", 81.5),)
            if row is None
            else tuple((k["name"], k["span_A"]) for k in row["mounts"])
        )
        starts = 0 if row is None or not row["motions"] else 8 if row["study"] == "size" else 16
        return Drawing(
            name,
            parts.Mesh(self.driver, follower),
            trace(tooth, edit),
            float(np.linalg.norm(offset[:2])),
            starts,
            allowed,
        )

    def pattern(self, name):
        """Apply any 16-digit sequence on the mixed study’s common core."""
        d = self._shape(name, instructions(name), BODY)
        if d.pair_mDa != 115570736 or d.total_shift_A > 0.05:
            raise ValueError("Changed mass or excessive lateral displacement")
        return d

    def drawing(self, name):
        row = self.layouts[name]
        if row["study"] == "mixed" and name != REFERENCE:
            d = self.pattern(name)
        else:
            d = self._shape(name, row["masks"], row["core"])
        a = d.mesh.follower
        if (
            d.pair_mDa != row["pair_mDa"]
            or len(a.atoms) != row["sites"]
            or not math.isclose(a.inertia, row["moment_Da_A2"], rel_tol=1e-12)
            or not math.isclose(2 * a.radius, row["diameter_A"], rel_tol=1e-12)
        ):
            raise ValueError("Different design dimensions or mass")
        return d

    def equilibrium(self, db, name, index):
        """Read an ASE point of the full-rim size trial, with bare AIREBO forces."""
        row = self.layouts[name]
        if row["study"] != "size" or type(index) is not int or index not in range(9):
            raise ValueError("Expected a Small Rim cycle point")
        item = geo.unique(db, "parts", "geometry", follower=row["follower"])
        self.drawing(name).check(item)
        measurement = geo.unique(db, "cycles", "size", body=name, index=index)
        offset = geo.unique(db, "trials", "size", body=name)["offset"] + index
        state = [
            r
            for batch in db.batches("states", "size", offset=offset, take=1)
            for r in batch.to_pylist()
        ]
        if len(state) != 1:
            raise ValueError("Missing atomic state")
        return gear_states.ase(item, measurement, state[0])


def local_costs(entries):
    factors = []
    for k, row in enumerate(entries):
        if row["index"] != k or type(row["index"]) is not int:
            raise ValueError("Missing angles")
        if any(type(v) is not int for k in ("plus", "minus") for v in row[k]):
            raise ValueError("Expected signed integer errors")
        values = tuple((0, a * a + b * b) for a, b in zip(row["plus"], row["minus"], strict=True))
        factors.append(search.Factor(tuple(row["teeth"]), values))
    if len(factors) != 256:
        raise ValueError("Incomplete torque grid")
    return factors


def search_table(db):
    return local_costs(rows(db, "costs", "mixed"))


def rms(table, pattern):
    """Compute the original stationary objective. Check eligibility separately."""
    instructions(pattern)
    if len(table) != 256:
        raise ValueError("Wrong contact table")
    misses, loss, _ = search.evaluate(table, tuple(map(int, pattern)))
    if misses:
        raise ValueError("Table includes missing measurements")
    return math.sqrt(loss / 512) / 1000
