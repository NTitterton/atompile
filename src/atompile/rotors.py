"""Assemble interlocking rotors from the released tables, without a CAD checkout.

Use program() before simulation and measured() to inspect archived initial
conditions. In particular the equilibrium phase is an outcome of seating.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from nanollm.gears import beam, carve, parts, tandem
from nanollm.geometry import Atoms
from nanollm.synthesis import space

from .atlas import referenced
from .fetch import digest

PROMPTS = ("assembly_prompts", "library_prompts", "powered_prompts")
MOTIONS = ("assembly_motion", "assembly_edits", "library_motion", "powered_motion")
LARGE = ("large_cycles", "long_drive", "large_motor")
REDUCER = ("reducer_prompts", "reducer_motion")
TABLES = (*PROMPTS, *MOTIONS, *LARGE, *REDUCER)
GAME_SPLITS = ("train", "play", "validation", "test")
SPLITS = (*GAME_SPLITS, "diagnostic")
PARTS = "assembly_parts"


def splits_for(name):
    """Valid partitions for a program or motion table, default partition first."""
    if name in LARGE:
        return ("diagnostic",)
    if name in REDUCER or name == "assembly_edits":
        return ("test",)
    if name in PROMPTS or name in MOTIONS:
        return GAME_SPLITS
    raise ValueError("Unknown assembly table or split")


def variant(row):
    """Decode an edited rotor, retaining the source site on each side of a severed bond."""
    key = row["part"]
    teeth = row["teeth"]
    if key not in (*space.KNOWN, "S32") or parts.PARTS[key][1] != teeth:
        raise ValueError("Unsupported gear")
    atoms = Atoms(
        np.asarray(row["atomic_numbers"], dtype=int),
        np.asarray(row["positions_angstrom"], dtype=float),
    )
    bonds = np.asarray(row["edges"], dtype=int)
    source = np.asarray(row["source_index"], dtype=int)
    removed = np.asarray(row["deleted"], dtype=int)
    caps = np.asarray(row["cap_bond_source"], dtype=int).reshape(-1, 2)
    retained = source[source >= 0]
    n, m = len(atoms), len(retained)
    recipe = tuple(row["operations"])
    rotor = parts.Rotor(".".join((key, *recipe)), teeth, atoms, bonds, row["source_id"])
    if (
        n < 2
        or atoms.xyz.shape != (n, 3)
        or not np.isfinite(atoms.xyz).all()
        or atoms.numbers.shape != (n,)
        or not np.isin(atoms.numbers, [1, 6]).all()
        or bonds.ndim != 2
        or bonds.shape[1] != 2
        or not len(bonds)
        or bonds.min() < 0
        or bonds.max() >= n
        or np.any(bonds[:, 0] == bonds[:, 1])
        or source.shape != (n,)
        or n != m + len(caps)
        or not np.array_equal(source[:m], retained)
        or not np.all(source[m:] == -1)
        or not np.all(atoms.numbers[m:] == 1)
        or not np.array_equal(np.sort(np.r_[retained, removed]), np.arange(m + len(removed)))
        or not np.isin(caps[:, 0], retained).all()
        or not np.isin(caps[:, 1], removed).all()
        or not math.isclose(rotor.inertia, row["inertia_amu_a2"], rel_tol=1e-11)
        or not math.isclose(
            float(np.where(atoms.numbers == 1, 1.008, 12.011).sum()), row["mass_da"], rel_tol=1e-11
        )
    ):
        raise ValueError("Bad rotor geometry or source mapping")
    degree = np.bincount(bonds.ravel(), minlength=n)
    if not np.where(atoms.numbers == 1, degree == 1, (degree == 3) | (degree == 4)).all():
        raise ValueError("Bad rotor coordination")
    if len(caps):
        added = bonds[-len(caps) :]
        if not np.array_equal(added[:, 1], np.arange(m, n)) or not np.array_equal(
            source[added[:, 0]], caps[:, 0]
        ):
            raise ValueError("Cap bond does not match source")
    for array in (atoms.numbers, atoms.xyz, bonds, retained, removed, caps):
        array.flags.writeable = False
    return carve.Variant(rotor, recipe, retained, caps, removed, dict(mass_da=row["mass_da"]))


@dataclass(frozen=True)
class Pair:
    mesh: parts.Mesh
    variants: tuple[carve.Variant, carve.Variant]
    mount: tandem.Mount
    pose: np.ndarray
    scale: float
    state: str

    def graph(self):
        """Return driver-first sites, global zero-based bond indices and contact edges."""
        a, b = self.mesh.place(self.pose)
        return dict(
            atomic_numbers=np.r_[a.numbers, b.numbers],
            positions_angstrom=np.vstack((a.xyz, b.xyz)),
            driver_count=np.asarray(len(a)),
            bonds=np.vstack((self.mesh.driver.bonds, self.mesh.follower.bonds + len(a))),
            **contacts(a, b, self.scale),
        )


def contacts(a, b, scale=1.0):
    """Sparse cross-shaft graph and pair energies and forces of the rigid screen.

    Each edge points to the follower site receiving the indicated force. It is
    the same switched, clamped Lennard-Jones law as gears/contact.c. Distances
    are unclamped so severe collisions remain identifiable.
    """
    if not 0.95 <= scale <= 1.05:
        raise ValueError("Bad diameter multiplier")
    sigmas = np.array([3.4, 3.025, 2.65]) * scale
    pairs = cKDTree(a.xyz).sparse_distance_matrix(
        cKDTree(b.xyz), 3 * sigmas[0], output_type="ndarray"
    )
    i, j = pairs["i"], pairs["j"]
    kind = (a.numbers[i] == 1).astype(int) + (b.numbers[j] == 1)
    take = np.flatnonzero(pairs["v"] < 3 * sigmas[kind])
    take = take[np.lexsort((j[take], i[take]))]
    i, j, kind = i[take], j[take], kind[take]
    length = pairs["v"][take]
    sigma = sigmas[kind]
    e4 = 4 * np.array([0.002843732471143, 0.002064935027177, 0.001499422575693])[kind]
    r = np.maximum(0.5, length)
    t = np.clip((r - 2.16 * sigma) / (0.84 * sigma), 0, 1)
    switch = 1 - t * t * (3 - 2 * t)
    grad = 6 * t * (1 - t) / (0.84 * sigma * r)
    p = (sigma / r) ** 6
    energy = e4 * p * (p - 1)
    factor = 6 * e4 * p * (2 * p - 1) / r**2 * switch + energy * grad
    return dict(
        contact_index=np.column_stack((i, j + len(a))),
        distance_angstrom=length,
        sigma_angstrom=sigma,
        energy_ev=energy * switch,
        force_on_follower_ev_a=(b.xyz[j] - a.xyz[i]) * factor[:, None],
    )


class Rig:
    """Verify only the dataset tables used, then reuse a cache of rotor shapes."""

    reference = PARTS
    identity = "part"

    def __init__(self, snapshot, *, sha256=None):
        self.root = Path(snapshot)
        path = self.root / "manifest.json"
        self.sha256 = digest(path)
        if sha256 is not None and self.sha256 != sha256:
            raise ValueError("Different AtomPile manifest")
        self.files = json.loads(path.read_bytes())["files"]
        self.table = lru_cache(maxsize=6)(self._table)
        self.part = lru_cache(maxsize=88)(self._part)
        entries = (
            self.table(self.reference, "reference")
            .read(columns=[self.identity, "edit"])
            .to_pylist()
        )
        self.lookup = {(r[self.identity], r["edit"]): i for i, r in enumerate(entries)}
        if len(self.lookup) != len(entries) or not entries:
            raise ValueError("Empty or repeated part identifier")

    def _table(self, name, split):
        if (name, split) != (self.reference, "reference") and (
            split not in splits_for(name)
            or (name in REDUCER) != (self.reference == "reducer_parts")
        ):
            raise ValueError("Unknown assembly table or split")
        file = name if name in (*LARGE, "large_parts") else f"{name}-{split}"
        key = f"data/{name}/{split}/{file}.parquet"
        entry = self.files.get(key)
        if not entry or entry["config"] != name or entry["split"] != split:
            raise ValueError(f"No {name}/{split} in this edition")
        table = pq.ParquetFile(referenced(self.root, self.files, key))
        if table.metadata.num_rows != entry["rows"]:
            raise ValueError("Changed table length")
        return table

    def row(self, name, split, index):
        table = self.table(name, split)
        if type(index) is not int or not 0 <= index < table.metadata.num_rows:
            raise ValueError("Row outside the table")
        for g in range(table.metadata.num_row_groups):
            count = table.metadata.row_group(g).num_rows
            if index < count:
                row = table.read_row_group(g).slice(index, 1).to_pylist()[0]
                if row.get("split", split) != split:
                    raise ValueError("Changed split")
                return row
            index -= count
        raise ValueError("Missing row group")

    def _part(self, key, edit):
        if (key, edit) not in self.lookup:
            raise ValueError(f"Unknown cut {edit} for {key}")
        return variant(self.row(self.reference, "reference", self.lookup[key, edit]))

    def _mount(self, pair, span, axial, clock):
        space.lower(pair)
        return tandem.Mount(span, axial, clock)

    def _build(self, pair, codes, span, axial, start, phase, scale, state):
        driver, follower = pair.split("-")
        try:
            fields = [int(x[1:]) for x in codes]
            if space.program_codes(fields) != list(codes):
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected five ordered program codes") from exc
        a, b, x, z, k = fields
        va, vb = self.part(driver, a), self.part(follower, b)
        d, f = va.part, vb.part
        if (
            x >= len(space.SPACING)
            or z >= len(space.AXIAL)
            or k >= f.teeth
            or type(start) is not int
            or not 0 <= start < d.teeth
            or not 0.95 <= scale <= 1.05
            or not abs(phase) <= 0.35
        ):
            raise ValueError("Invalid mount, start or phase")
        if start:
            d = beam.reorient(d, start * d.period)
        mesh = parts.Mesh(d, f)
        mount = self._mount(pair, span, axial, (k - start) % f.teeth)
        pose = mesh.poses(0, mount.clock, span, axial)
        pose[1] += f.period * phase
        return Pair(mesh, (va, vb), mount, pose, scale, state)

    def program(self, prompt, codes):
        """Nominal proposal without using outcomes, teacher labels or initial seating."""
        if (
            not codes
            or len(codes) != 5
            or any(
                token not in legal
                for token, legal in zip(codes, prompt["legal_codes"], strict=True)
            )
        ):
            raise ValueError("Illegal assembly proposal")
        x, z = (int(code[1:]) for code in codes[2:4])
        if not 0 <= x < len(space.SPACING) or not 0 <= z < len(space.AXIAL):
            raise ValueError("Invalid spacing code")
        return self._build(
            prompt["pair"],
            codes,
            round(prompt["center_distance_angstrom"] + space.SPACING[x], 6),
            prompt["center_axial_angstrom"] + space.AXIAL[z],
            0,
            0,
            1.0,
            "proposal",
        )

    def measured(self, row):
        """Archived initial pose. A failed seating has only the requested registration."""
        failed = row["status"] == "unseated"
        phase = row["initial_phase_teeth"]
        if failed != (phase is None) or failed and row["steps"]:
            raise ValueError("Inconsistent seating information")
        pair = self._build(
            row["pair"],
            row["codes"],
            row["span_angstrom"],
            row["axial_angstrom"],
            row["driver_start"],
            0 if failed else phase,
            row["sigma_multiplier"],
            "unseated_registration" if failed else "seated",
        )
        if row["follower_start"] != pair.mount.clock or any(
            name in row and row[name] != int(row["codes"][i][1:])
            for i, name in ((0, "driver_edit"), (1, "follower_edit"), (4, "registration"))
        ):
            raise ValueError("Program and measured placement disagree")
        return pair


class ReducerRig(Rig):
    """The 4:1 test fixes the mount but may enter on any recorded driver tooth."""

    reference = "reducer_parts"

    def _mount(self, pair, span, axial, clock):
        from nanollm.gears.large import Mount

        if pair != "S8-S32":
            raise ValueError("Expected the 4:1 reducer")
        return Mount(span, axial, clock)

    def _build(self, pair, codes, span, axial, start, phase, scale, state):
        if list(codes[2:]) != ["204", "303", "400"]:
            raise ValueError("This installation has a fixed mount")
        return super()._build(pair, codes, span, axial, start, phase, scale, state)


class LargeRig(Rig):
    """Resolve S16-S32 poses in the archived frame, including guide displacement."""

    reference = "large_parts"
    identity = "rotor"

    def _part(self, key, edit):
        if (key, edit) not in self.lookup:
            raise ValueError("Unknown large rotor cut")
        row = self.row(self.reference, "reference", self.lookup[key, edit])
        return variant(
            dict(
                row,
                part=key,
                source_id=row["source"],
                teeth=parts.PARTS[key][1],
                operations=row["recipe"],
                edges=row["bond_index"],
                source_index=row["retained"] + [-1] * len(row["cap_edges"]),
                deleted=row["removed"],
                cap_bond_source=row["cap_edges"],
                mass_da=float(np.where(np.array(row["atomic_numbers"]) == 1, 1.008, 12.011).sum()),
            )
        )

    def program(self, prompt, codes):
        raise ValueError("The large-pair tables contain measured designs only")

    def measured(self, row, *, step=None):
        from nanollm.gears.large import Mount

        va = self.part("S16", row["driver_edit"])
        vb = self.part("S32", row["follower_edit"])
        start = row["start"]
        if not 0 <= start < 32 or not 0.95 <= row["sigma_multiplier"] <= 1.05:
            raise ValueError("Invalid large rotor registration")
        driver = va.part
        if start % 16:
            driver = beam.reorient(driver, (start % 16) * driver.period)
        mesh = parts.Mesh(driver, vb.part)
        mount = Mount(row["span_angstrom"], row["axial_angstrom"], row["clock"])
        pose = mesh.poses(0, mount.clock, mount.span, mount.axial)
        state = "seated"
        if step is not None:
            if type(step) is not int or step < 0:
                raise ValueError("Choose an archived integration step")
            samples = [s for s in row.get("samples", []) if s["step"] == step]
            if len(samples) != 1:
                raise ValueError("No sample saved at this integration step")
            point = samples[0]
            pose[0] = point["driver_rad" if "travel_angstrom" in point else "drive_rad"]
            pose[1] = point["follower_rad" if "travel_angstrom" in point else "output_rad"]
            pose[2] += point.get("travel_angstrom", 0.0)
            phase = (
                (pose[1] - np.pi) / mesh.follower.period
                - (mount.clock + 0.5)
                + pose[0] / driver.period
            )
            if (
                not np.isfinite(pose).all()
                or not math.isclose(phase, point["phase_teeth"], abs_tol=1e-10)
                or not math.isclose(point["time_ps"], step * row["dt_ps"], abs_tol=1e-9)
            ):
                raise ValueError("Inconsistent shaft angles or time stamp")
            state = "sample"
        elif row["status"] == "unseated":
            state = "unseated_registration"
        else:
            phase = (
                row["initial_phase_teeth"]
                if "initial_phase_teeth" in row
                else row["samples"][0]["phase_teeth"]
            )
            if phase is None or not abs(phase) <= 0.35 + 1e-12:
                raise ValueError("Unknown initial phase")
            pose[1] += mesh.follower.period * phase
        return Pair(mesh, (va, vb), mount, pose, row["sigma_multiplier"], state)
