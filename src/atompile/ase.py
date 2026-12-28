"""Convert the aligned frame stream or carbon edition to ASE single-point observations."""

from __future__ import annotations

import numpy as np

from . import force_policy, index, stream

INFO = (
    "source",
    "object",
    "source_row",
    "lock_id",
    "frame_row",
    "geometry_sha256",
    "group",
    "method",
    "software",
    "series",
    "step",
    "force_origin",
    "force_discrepancy",
    "large_residual",
)


def _checked(batch):
    """Require the aligned view. Raw frame files can contain reordered force labels."""
    if not batch.select(stream.SCHEMA.names).schema.equals(stream.SCHEMA):
        raise ValueError("Unexpected frame types")
    keys, groups, splits, _ = index.batch_keys(batch)
    if (
        not index.hex_column(keys).equals(batch["geometry_sha256"])
        or groups != batch["group"].to_pylist()
        or splits != batch["composition_split"].to_pylist()
        or batch["in_audit"].null_count
    ):
        raise ValueError("Changed coordinates or composition split")
    for row in batch.to_pylist():
        split = "audit" if row["in_audit"] else row["composition_split"]
        if row.get("split", split) != split:
            raise ValueError("Different physical split")
        labels = {}
        if row["energy_ev"] is not None:
            if not np.isfinite(row["energy_ev"]):
                raise ValueError("Invalid energy")
            labels["energy"] = row["energy_ev"]
        aligned = not force_policy.trusted(row["source"])
        forces = row["forces_ev_a"]
        origin = None
        if forces:
            forces = np.asarray(forces, dtype=float)
            if forces.shape != (row["n_atoms"], 3) or not np.isfinite(forces).all():
                raise ValueError("Invalid site forces")
            labels["forces"] = forces
            origin = "ani_reference" if aligned else "frame"
        if (
            not row["source"]
            or (aligned and "forces" not in labels)
            or (row["force_discrepancy"] is not None) != aligned
            or row["force_origin"] != origin
        ):
            raise ValueError("Missing or inconsistent force provenance")
        yield row, split, labels


def iter_atoms(batches):
    """Yield ASE Atoms with stored energies (eV) and forces (eV/Å) where available.

    Pass complete Arrow batches from frame_batches or the carbon_forces table.
    No cell wrapping, site constraints, charge assignment or stress conversion is done.
    """
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    for batch in batches:
        if not set(stream.SCHEMA.names).issubset(batch.schema.names):
            raise ValueError("Use frame_batches or complete carbon_forces records")
        if not len(batch):
            continue
        for row, split, labels in _checked(batch):
            info = {k: row[k] for k in INFO if row.get(k) is not None}
            atoms = Atoms(
                numbers=row["atomic_numbers"],
                positions=row["positions_angstrom"],
                cell=row["cell_angstrom"],
                pbc=row["pbc"],
                info=dict(info, split=split),
            )
            if labels:
                atoms.calc = SinglePointCalculator(atoms, **labels)
            yield atoms


def _bevel_sites(db, layout, split):
    import pyarrow as pa

    table = pa.Table.from_batches(list(db.batches("sites", split)))
    expected, _ = layout.reference()
    if not expected.equals(table):
        raise ValueError("Different right-angle drawing, site order or masks")
    return table


def _bevel(table, x, **info):
    from ase import Atoms

    from nanollm.bevel import geometry

    z = table["number"].to_numpy()
    atoms = Atoms(numbers=z, masses=geometry.mass(z), positions=x, pbc=False, info=info)
    atoms.new_array("site", table["site"].to_numpy().copy())
    atoms.new_array("component", np.array(table["component"].to_pylist(), dtype="U6"))
    return atoms


def iter_bevel_motion(db, run, *, member=None):
    """Read one Launch, Pitch or Restart run in ASE units, including its initial state.

    A selected AIMNet2 member labels the mean trajectory at the saved positions.

    The ordinary single-point forces include interactions at constrained sites.
    The end groups and tube anchors are masks, so get_forces() does not zero them.
    The histories do not supply an ASE integrator, motor or thermostat.
    """
    from ase import units
    from ase.calculators.singlepoint import SinglePointCalculator

    from nanollm.bevel import launch_data

    sites = _bevel_sites(db, launch_data, "train")
    meta = launch_data.find(db, run)
    modes = np.asarray(sites["actuation"].to_pylist())
    mask = np.asarray(sites["rim"].to_pylist(), dtype=bool)
    fields = ("stage", "assembly", "start", "program", "step_fs", "load_pn_nm", "seed", "method")
    more = {k: meta[k] for k in fields if meta.get(k) is not None}
    model = meta.get("force_model", "AIREBO")
    if member is not None:
        from nanollm.bevel import restart_data

        if (
            type(member) is not int
            or member not in range(4)
            or model != restart_data.LABELS["ensemble"]
        ):
            raise ValueError("Choose member 0 through 3 on a neural restart")
        history = restart_data.paired(db, run)
        more["member"] = member
        more["trajectory_model"] = model
        model = "AIMNet2-wB97M-D3"
    else:
        history = ((frame, None) for frame in launch_data.read_frames(db, run))
    for frame, field in history:
        if not np.isclose(frame.time_ps, frame.step * meta["step_fs"] / 1000, rtol=0, atol=1e-12):
            raise ValueError("Frame and integration clock do not match")
        atoms = _bevel(
            sites,
            frame.positions,
            manifest_sha256=db.sha256,
            run=run,
            step=frame.step,
            time_ps=frame.time_ps,
            force_model=model,
            split="train",
            **more,
        )
        atoms.new_array("rim", mask.copy())
        for key in ("motor", "load", "fixed"):
            atoms.new_array(key, modes == key)
        atoms.set_velocities(frame.velocities / (1000 * units.fs))
        if field is None:
            atoms.calc = SinglePointCalculator(atoms, energy=frame.energy_ev, forces=frame.forces)
        else:
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=field.energy[member],
                forces=field.force[member],
                charges=field.charge[member],
            )
        yield atoms


def iter_bevel_forces(db, *, member=None, offset=0, take=None):
    """Stream stationary Bevel Flex or Bevel Forces test states, keeping energy references separate.

    The default reads AIREBO labels where present. Choose member 0–3 on Bevel
    Forces for one AIMNet2 energy, charge and force prediction at the same pose.
    These are extrapolations on a very large cluster. Use the stored support
    masks to select sites after reading all physical forces.
    """
    from ase.calculators.singlepoint import SinglePointCalculator

    from nanollm.bevel import crosscheck, relaxed

    if member is not None and (
        type(member) is not int or member not in range(4) or "predictions" not in db.counts
    ):
        raise ValueError("Select member 0 to 3 on Bevel Forces")
    sites = _bevel_sites(db, relaxed, "test")
    source = relaxed.frames if member is None else crosscheck.predictions
    for item in source(db, offset=offset, take=take):
        state = item if member is None else item.frame
        info = {k: v for k, v in state.info.items() if k != "energy_ev" and v is not None}
        atoms = _bevel(sites, state.positions, manifest_sha256=db.sha256, split="test", **info)
        for key in relaxed.SUPPORTS:
            name = "fixed_" + key
            atoms.new_array(name, np.array(sites[name].to_pylist(), dtype=bool))
        if member is not None:
            atoms.info.update(force_model="AIMNet2-wB97M-D3", member=member)
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=float(item.energy[member]),
                charges=item.charges[member],
                forces=item.forces[member],
            )
        elif state.forces is not None:
            atoms.info.update(force_model="AIREBO")
            atoms.calc = SinglePointCalculator(
                atoms, energy=state.info["energy_ev"], forces=state.forces
            )
        yield atoms


def gear_start(drawings, row):
    """Return (ASE atoms, zero-based bonds) for a seated S8–H16 launch.

    Pass a nanollm.rival.drawings.Drawings inventory and a single launch row,
    including the initial phase. Rows record the installed geometry. The
    reaction peaks and work measurements describe the subsequent motion and
    are not per-atom labels for this pose.
    """
    from ase import Atoms

    if row["status"] == "unseated":
        raise ValueError("An unseated launch has no initial pose")
    if row["status"] not in ("completed", "slipped", "collision"):
        raise ValueError("Unknown launch status")
    name = row["case"]
    if name not in ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse"):
        raise ValueError("Expected a signed launch case")
    if any(type(row[k]) is not int or row[k] not in range(16) for k in ("clock", "register")):
        raise ValueError("Invalid tooth register")
    if any(
        type(row[k]) not in (int, float) or not np.isfinite(row[k])
        for k in (
            "initial_phase_teeth",
            "span_angstrom",
            "axial_angstrom",
            "load_pn_nm",
            "pitch_ps",
            "sigma_multiplier",
        )
    ):
        raise ValueError("Incomplete installation")
    if (
        name.startswith("cold") != row["cold_start"]
        or np.sign(row["load_pn_nm"]) != (1 if name.endswith("forward") else -1)
        or min(row["pitch_ps"], row["span_angstrom"], row["sigma_multiplier"]) <= 0
    ):
        raise ValueError("Inconsistent launch case or installation")
    keys = (("S8", row["driver_cut"]), ("H16", row["follower_cut"]))
    if any(type(k[1]) is not int or k not in drawings.parts_by_cut for k in keys):
        raise ValueError("Missing rotor cut")
    left, right = drawings.pose(row)
    lengths = len(left), len(right)
    local = [drawings.parts_by_cut[k].bonds for k in keys]
    bonds = np.concatenate((local[0], local[1] + len(left)), axis=0).astype(np.int64)
    numbers = np.concatenate((left.numbers, right.numbers))
    xyz = np.vstack((left.xyz, right.xyz))
    info = {
        k: row[k]
        for k in (
            "id",
            "candidate",
            "case",
            "mesh",
            "start",
            "register",
            "clock",
            "initial_phase_teeth",
            "span_angstrom",
            "axial_angstrom",
            "sigma_multiplier",
            "load_pn_nm",
            "pitch_ps",
            "driver_cut",
            "follower_cut",
            "cold_start",
        )
    }
    atoms = Atoms(numbers=numbers, positions=xyz, pbc=False, info=info)
    atoms.new_array("component", np.repeat(np.array(["S8", "H16"]), lengths))
    atoms.new_array("site", np.concatenate([np.arange(n, dtype=np.int32) for n in lengths]))
    return atoms, bonds


def iter_fixed_torque(db, drawings, installation, *, design="trained", case="warm_forward"):
    """Yield (ASE Atoms, zero-based bonds) for the saved samples of one Fixed Torque start.

    Supply the Fixed Torque Snapshot, Drawings.open on Fixed Gears, an ID such
    as "test.0000", and a mounting and launch case. Samples are irregular.
    Positions are in angstroms, momenta use ASE units, and info["time_ps"] is
    measured from the start. info records shaft speeds in rad/ps and the net
    contact force on the follower in eV/angstrom. No per-site forces are inferred.
    The trajectory can end in a slip or collision. An unseated launch has no frames.
    """
    from .fixed_motion import frames, read

    yield from frames(drawings, *read(db, installation, design, case))
