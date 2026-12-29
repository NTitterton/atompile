"""Reconstruct Rebuild cuts, cap bonds, seated positions and launch velocities.

Uses only the AtomPile rotor, game and measurement tables. No CAD checkout,
native code, trained weights or trajectory simulation is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyarrow.compute as pc

from nanollm.gears import carve, parts
from nanollm.geometry import Atoms

from . import rebuild_game as game
from . import shim_game, shim_lookup, shim_results

SIZES = {"S8": 4518, "H16": 11882}
MASKS = {"S8": (0, 128, 832), "H16": (0, 963)}
PITCHES = {"train": 16, "screen": 16, "test": 16, "refine": 16, "endurance": 48}


def original(row):
    name = row["rotor"]
    n = SIZES[name]
    z = np.asarray(row["atomic_numbers"])
    xyz = np.asarray(row["positions_angstrom"], float)
    bonds = np.asarray(row["bond_index"])
    if (
        z.shape != (n,)
        or z.dtype.kind not in "iu"
        or xyz.shape != (n, 3)
        or not np.isfinite(xyz).all()
        or not np.isin(z, (1, 6)).all()
        or bonds.ndim != 2
        or bonds.shape[1] != 2
        or not len(bonds)
        or bonds.dtype.kind not in "iu"
        or bonds.min() < 0
        or bonds.max() >= n
        or not row["origin"]
        or type(row["teeth"]) is not int
        or row["teeth"] != int(name[1:])
    ):
        raise ValueError("Invalid intact rotor")
    return parts.Rotor(name, row["teeth"], Atoms(z, xyz), bonds.astype(int), row["origin"])


def recover(rows):
    """Re-cut both intact graphs. Compare every stored atom, edge and original index."""
    saved = {}
    for item in rows:
        k = item["rotor"], item["mask"]
        if k in saved or k[0] not in MASKS or type(k[1]) is not int or k[1] not in MASKS[k[0]]:
            raise ValueError("Unknown or duplicate rotor")
        saved[k] = item
    if len(saved) != sum(map(len, MASKS.values())):
        raise ValueError("Missing Rebuild rotor")
    out = {}
    for side, masks in MASKS.items():
        base = saved[side, 0]
        src = original(base)
        graph = carve.neighbors(src)
        families = carve.identify(src, *graph)
        for mask in masks:
            row = saved[side, mask]
            recipe = tuple(k for j, k in enumerate(carve.TYPES) if mask & (1 << j))
            v = carve.cut(src, graph, families, recipe)
            p = v.part
            if (
                row["rows"] != list(recipe)
                or row["cap_length_angstrom"] != carve.LENGTH
                or any(row[k] != base[k] for k in ("teeth", "source", "origin"))
                or row["retained"] != v.retained.tolist()
                or row["removed"] != v.removed.tolist()
                or row["caps"] != v.caps.tolist()
                or row["bond_index"] != p.bonds.tolist()
                or row["atomic_numbers"] != p.atoms.numbers.tolist()
                or np.shape(row["positions_angstrom"]) != p.atoms.xyz.shape
                or not np.allclose(row["positions_angstrom"], p.atoms.xyz, atol=2e-11, rtol=0)
            ):
                raise ValueError("Stored geometry differs from the cut on the original graph")
            out[side, mask] = v
    return out


def unique(db, table, split, **conditions):
    selected = []
    for batch in db.batches(table, split):
        mask = None
        for name, value in conditions.items():
            column = (
                batch.column(batch.schema.get_field_index(name))
                if name in batch.schema.names
                else None
            )
            if column is None:
                raise ValueError("Missing lookup column")
            check = pc.equal(column, value)
            mask = check if mask is None else pc.and_(mask, check)
        selected.extend(batch.filter(mask).to_pylist())
        if len(selected) > 1:
            raise ValueError("Ambiguous physical start")
    if len(selected) != 1:
        raise ValueError("Missing physical start")
    return selected[0]


def read(db, stage, i, move, drive, case):
    if (
        stage not in PITCHES
        or type(i) is not int
        or i not in range(game.STAGES[stage])
        or move not in game.MOVES
        or drive not in shim_game.STARTS
        or case not in shim_game.CASES
    ):
        raise ValueError("Use a Rebuild site, assembly, drive and start case")
    split = "train" if stage == "train" else "test"
    uid = f"{stage}.{i:04d}"
    row = game.validate(unique(db, "games", split, id=uid), stage, i)
    c = row["candidate"][game.MOVES.index(move)]
    trial = unique(db, "measurements", split, id=uid, candidate=c, drive=drive, case=case)
    return row, trial


def match(row, trial):
    """Map the physical candidate back to the installation and any original Shims source."""
    stage = row["stage"]
    i = int(row["id"].split(".")[-1])
    game.validate(row, stage, i)
    return _match_checked(row, trial)


def _match_checked(row, trial):
    stage = row["stage"]
    j = trial["candidate"]
    if type(j) is not int or j not in row["candidate"] or trial["id"] != row["id"]:
        raise ValueError("Unmatched Rebuild installation")
    slot = row["candidate"].index(j)
    case, drive = trial["case"], trial["drive"]
    if case not in shim_game.CASES or drive not in shim_game.STARTS:
        raise ValueError("Unknown launch")
    index = 4 * shim_game.STARTS.index(drive) + shim_game.CASES.index(case)
    b = row["machines"][slot]
    start, dx, dz, pitch, load, scale = game.conditions(row["installation"])
    source = None
    panel = stage
    if stage == "train" and slot < 3:
        panel = "shims"
        source = shim_lookup.menu(row["installation"]).index(b)
    elif stage == "screen" and slot == 0:
        panel = "opening"
    expected = dict(
        panel=panel,
        source_id=row["source_id"] if panel == "shims" else None,
        source_candidate=source,
        clock=(b["clock"] - start) % 16,
        driver_start=start,
        span_angstrom=b["span"] + dx,
        axial_angstrom=b["axial"] + dz,
        cold=case.startswith("cold"),
        pitch_ps=pitch,
        scale=scale,
        load_pn_nm=-load if case.endswith("reverse") else load,
        pitches=PITCHES[stage],
        admissible=bool(row["passed"][slot][index]),
    )
    if any(trial[k] != val for k, val in expected.items()):
        raise ValueError("Different physical conditions or outcome")
    return b


def verify_starts(drawings, games, measurements):
    """Match each measurement to exactly one physical start. Compare torque inertia in eV ps².

    Recover the moments from the two graphs independently of the contact
    kernels. Count differences in seated phases across the two drives. A failed
    seating is counted, never assigned the nominal register as its true phase.
    """
    by_id = {}
    for row in games:
        i = int(row["id"].split(".")[-1])
        if row["id"] in by_id:
            raise ValueError("Repeated Rebuild game")
        by_id[row["id"]] = game.validate(row, row["stage"], i)
    factor = 1.66053906892e-27 * 1e4 / 1.602176634e-19
    moments = {}
    for key, v in drawings.parts_by_mask.items():
        x = v.part.atoms
        masses = np.where(x.numbers == 1, 1.008, 12.011)
        r2 = x.xyz[:, 0] ** 2 + x.xyz[:, 1] ** 2
        moments[key] = float(np.dot(masses, r2) * factor)
    phases = {}
    unseated = torque = 0
    for v in measurements:
        uid = v["id"]
        if uid not in by_id:
            raise ValueError("Unexpected Rebuild game")
        b = _match_checked(by_id[uid], v)
        phase = v["initial_phase_teeth"]
        if v["status"] == "unseated":
            if phase is not None or v["admissible"]:
                raise ValueError("Unseated run with measured phase or a pass")
            unseated += 1
        else:
            seated(v)
        if v["drive"] == "torque":
            for which, k in (
                ("driver", ("S8", b["s8_mask"])),
                ("follower", ("H16", b["h16_mask"])),
            ):
                expected = moments[k]
                got = v[which + "_inertia_ev_ps2"]
                if type(got) not in (float, int) or not math.isclose(
                    got, expected, rel_tol=1e-11, abs_tol=1e-11
                ):
                    raise ValueError("Different polar moment of inertia")
            torque += 1
        k = uid, v["candidate"], v["case"]
        pair = phases.setdefault(k, {})
        if v["drive"] in pair:
            raise ValueError("Repeated start")
        pair[v["drive"]] = phase
    expected_pairs = 4 * sum(len(set(q["candidate"])) for q in by_id.values())
    if len(phases) != expected_pairs or any(len(q) != 2 for q in phases.values()):
        raise ValueError("Missing start")
    return dict(
        games=len(by_id),
        measurements=2 * expected_pairs,
        unseated=unseated,
        torque=torque,
        phase_disagreements=sum(q["speed"] != q["torque"] for q in phases.values()),
    )


def seated(trial):
    phase = trial["initial_phase_teeth"]
    if (
        trial["status"] not in ("completed", "slipped", "collision")
        or type(phase) not in (float, int)
        or not abs(phase) <= 0.35
    ):
        raise ValueError("Expected a seated start with a measured phase")
    return phase


def indices(item):
    n = len(item.part.atoms)
    z = np.full((n, 3), -1, dtype=np.int32)
    z[: len(item.retained), 0] = item.retained
    z[len(item.retained) :, 1:] = item.caps
    return z


def velocity(w, points):
    return w * np.column_stack((-points[:, 1], points[:, 0], np.zeros(len(points))))


@dataclass
class Drawings:
    parts_by_mask: dict

    @classmethod
    def from_tables(cls, db):
        return cls(recover(shim_results.rows(db, "rotors", "geometry")))

    def launch(self, row, trial):
        b = match(row, trial)
        phase = seated(trial)
        left = self.parts_by_mask["S8", b["s8_mask"]]
        right = self.parts_by_mask["H16", b["h16_mask"]]
        a, c = left.part, right.part
        alpha = a.period * trial["driver_start"]
        beta = math.pi + c.period * (trial["clock"] + 0.5) + c.period * phase
        driver = a.placed(alpha)
        follower = c.placed(beta)
        w = (
            0.0
            if trial["cold"]
            else math.copysign(a.period / trial["pitch_ps"], trial["load_pn_nm"])
        )
        v = -w * a.teeth / c.teeth
        placed = follower.xyz + [trial["span_angstrom"], 0.0, trial["axial_angstrom"]]
        ids = np.vstack((indices(left), indices(right)))
        return dict(
            atomic_numbers=np.r_[driver.numbers, follower.numbers],
            positions_angstrom=np.vstack((driver.xyz, placed)),
            velocities_angstrom_ps=np.vstack((velocity(w, driver.xyz), velocity(v, follower.xyz))),
            component=np.repeat(np.asarray(["S8", "H16"]), [len(driver), len(follower)]),
            site=np.r_[np.arange(len(driver)), np.arange(len(follower))],
            source_site=ids[:, 0],
            cap_from=ids[:, 1],
            cap_toward=ids[:, 2],
            bond_index=np.vstack((a.bonds, c.bonds + len(driver))),
        )

    def ase(self, row, trial):
        """Return (ASE atoms, bonds). The brake work is a trajectory label."""
        from ase import Atoms as ASEAtoms
        from ase import units

        d = self.launch(row, trial)
        atoms = ASEAtoms(numbers=d["atomic_numbers"], positions=d["positions_angstrom"], pbc=False)
        atoms.set_masses(np.where(d["atomic_numbers"] == 1, 1.008, 12.011))
        atoms.set_velocities(d["velocities_angstrom_ps"] / (1000 * units.fs))
        for k in ("component", "site", "source_site", "cap_from", "cap_toward"):
            atoms.new_array(k, d[k].copy())
        atoms.info.update(
            {
                k: trial[k]
                for k in (
                    "id",
                    "candidate",
                    "drive",
                    "case",
                    "initial_phase_teeth",
                    "driver_start",
                    "span_angstrom",
                    "axial_angstrom",
                    "clock",
                    "pitch_ps",
                    "load_pn_nm",
                    "scale",
                )
            }
        )
        return atoms, d["bond_index"]
