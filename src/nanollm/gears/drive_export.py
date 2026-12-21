"""Export two loaded shafts and check the contribution from each contact plane."""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.geometry import Atoms
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN

from . import backdrive as b
from . import dynamics, exchange, parts, reversing, tandem


def lookup(plan, case, mode, shaft):
    if type(case) is int:
        for row in reversing.schedules(plan):
            if row["case"] == case and row["mode"] == mode and row["spec"]["input"] == shaft:
                return b.Trial(**row["spec"])
    raise ValueError("No such case under that start and time step")


def assignment(args):
    plan = reversing.read(reversing.PLAN)
    if args.program:
        doc = reversing.read(args.program)
        if (
            not isinstance(doc, dict)
            or set(doc) != {"program", "flipped"}
            or type(doc["flipped"]) is not bool
            or not isinstance(doc["program"], dict)
        ):
            raise ValueError("Expected a program and flipped flag")
        flipped = doc["flipped"]
        try:
            p = b.Program(**doc["program"])
        except TypeError as exc:
            raise ValueError("Invalid shaft program fields") from exc
        variant = "custom"
    else:
        variant = args.variant or "staggered"
        flipped, p = reversing.arms(plan)[variant]
    if args.case is not None:
        if any(x is not None for x in (args.load, args.pitch, args.start, args.dt, args.pitches)):
            raise ValueError("A stored case fixes the speed, load, initial angle and time grid")
        t = lookup(plan, args.case, args.mode, args.input)
    else:
        load = args.load if args.load is not None else (-450 if args.input == "S16" else 900)
        options = {
            k: getattr(args, k) for k in ("start", "dt", "pitches") if getattr(args, k) is not None
        }
        if args.mode == "half":
            if args.dt is not None:
                raise ValueError("Use either half step or an explicit time step")
            options["dt"] = 0.01
        t = b.Trial(
            args.input,
            load,
            50 if args.pitch is None else args.pitch,
            cold=args.mode == "rest",
            **options,
        )
    return p, t, flipped, dict(variant=variant, case=args.case, mode=args.mode)


def components(program, spec):
    variants = [b.retrofit.variants("S8")[program.small], b.retrofit.variants("S16")[program.large]]
    return variants[::-1] if spec.input == "S16" else variants


def plane(rotor, index, count):
    n = len(rotor.atoms) // count
    start = index * n
    use = (rotor.bonds[:, 0] >= start) & (rotor.bonds[:, 0] < start + n)
    bonds = rotor.bonds[use] - start
    if len(rotor.atoms) != n * count or not np.all((bonds >= 0) & (bonds < n)):
        raise ValueError("A contact plane contains only part of a rotor")
    sel = slice(start, start + n)
    return parts.Rotor(
        rotor.key,
        rotor.teeth,
        Atoms(rotor.atoms.numbers[sel], rotor.atoms.xyz[sel]),
        bonds,
        rotor.origin,
    )


def decompose(mesh, mount, spec, count, trace):
    """Independently calculate signed vectors on the follower and recover the drive trace."""
    mats = [
        parts.Mesh(plane(mesh.driver, j, count), plane(mesh.follower, j, count))
        for j in range(count)
    ]
    for i in range(0, len(trace), 4096):
        samples = trace[i : i + 4096]
        poses = np.empty((len(samples), 4))
        poses[:, :2] = samples[:, 1:3]
        poses[:, 2:] = [mount.span, mount.axial]
        fields = np.stack([m.contacts(poses, scale=spec.scale) for m in mats], axis=1)
        total = fields.sum(axis=1)
        v = fields[:, :, 1:4] * EV_PER_ANGSTROM_TO_NN
        expected = np.column_stack(
            (
                total[:, 0],
                -total[:, 4],
                total[:, 5],
                fields[:, :, 7].min(1),
                np.linalg.norm(v.sum(1), axis=1),
            )
        )
        if not np.allclose(samples[:, 5:], expected, rtol=1e-8, atol=1e-7):
            raise ValueError("Separate contact planes do not reconstruct the measured loads")
        yield v


def peaks(vectors):
    f = np.linalg.norm(vectors, axis=2)
    total = np.linalg.norm(vectors.sum(1), axis=1)
    return dict(
        peak_resultant_nn=float(total.max()),
        peak_each_nn=f.max(0).tolist(),
        step_each=f.argmax(0).tolist(),
        peak_sum_of_magnitudes_nn=float(f.sum(1).max()),
        vectors_at_peak_nn=vectors[int(total.argmax())].tolist(),
    )


def describe(variant, rotor, count):
    info = variant.manifest()
    for field in ("atoms", "bonds", "deleted_carbons", "deleted_sites", "hydrogen_caps", "mass_da"):
        info[field] *= count
    info.update(key=rotor.key, teeth=rotor.teeth, inertia_amu_a2=rotor.inertia, copies=count)
    return info


def operation(t):
    return dict(
        load_pn_nm=t.load,
        pitch_ps=t.pitch,
        goal="delivery",
        support_nn=t.support,
        pitches=t.pitches,
        max_dt_ps=t.dt,
        cold=t.cold,
    )


def verify_request(src, p, t):
    if type(src["flipped"]) is not bool:
        raise ValueError("Invalid shaft assignment")
    if (
        src["mode"] not in ("warm", "rest", "half")
        or t.cold != (src["mode"] == "rest")
        or src["mode"] == "half"
        and t.dt != 0.01
    ):
        raise ValueError("Changed start or time step")
    if src["case"] is not None or src["variant"] != "custom":
        plan = reversing.read(reversing.PLAN)
        if src["case"] is not None and lookup(plan, src["case"], src["mode"], t.input) != t:
            raise ValueError("Changed installation")
        if src["variant"] != "custom" and reversing.arms(plan).get(src["variant"]) != (
            src["flipped"],
            p,
        ):
            raise ValueError("Changed track variant")


def write(folder, p, t, flip, info):
    mesh, mount = reversing.placement(p, t, flip)
    variants = components(p, t)
    count = 1 if p.stagger is None else 2
    obs = reversing.simulate(p, t, flip)
    credit = reversing.check(p, t, obs)
    provenance = dict(
        **info,
        study="shaft-swap-v1",
        program=asdict(p),
        flipped=flip,
        trial=asdict(t),
        cad=digest(parts.REFERENCE),
        credit=credit,
        reference_work_ev=t.reference_work,
    )
    files = {}
    pose = mesh.poses(0, 0, mount.span, mount.axial)
    seated = obs["status"] != "unseated"
    if seated:
        motion = tandem.run(
            mesh,
            mount,
            load_pn_nm=t.load,
            pitch_ps=t.pitch,
            pitches=t.pitches,
            dt=t.dt,
            scale=t.scale,
            cold=t.cold,
            phase=obs["initial_phase_teeth"],
        )
        if any(obs[k] != v for k, v in motion.metrics.items()):
            raise ValueError("Different measured response on replay")
        pose[:2] = motion.trace[0, 1:3]
        np.save(folder / "motion.npy", motion.trace, allow_pickle=False)
        files["motion.npy"] = digest(folder / "motion.npy")
        force = folder / "track_forces_nn.npy"
        data = np.lib.format.open_memmap(
            force, mode="w+", dtype="<f8", shape=(len(motion.trace), count, 3)
        )
        first = 0
        for segment in decompose(mesh, mount, t, count, motion.trace):
            data[first : first + len(segment)] = segment
            first += len(segment)
        data.flush()
        if first != len(motion.trace):
            raise ValueError("Incomplete plane decomposition")
        provenance.update(plane_loads=peaks(data), plane_sha256=digest(force))
        del data
    files.update(exchange.write_geometry(folder, mesh, pose, variants, copies=count))
    result = dict(
        version="rotor-pair-v1",
        files=files,
        source=provenance,
        driver=describe(variants[0], mesh.driver, count),
        follower=describe(variants[1], mesh.follower, count),
        placement=asdict(mount),
        state="loaded" if seated else "unseated_registration",
        initial_pose_rad_rad_angstrom_angstrom=pose.tolist(),
        composition=dict(tandem.composition(mesh, mount), tracks=count),
        operation=operation(t),
        simulation=obs,
        trajectory_columns=list(dynamics.COLUMNS) if seated else [],
        assumptions=[
            "fixed parallel axes",
            "rigid rotors",
            "no axle mass or compliance",
            "rest start" if t.cold else "warm start",
            "linear viscous load",
            "support gate uses resultant force",
        ],
    )
    atomic_json(folder / "pair.json", result)
    return result


def check(folder):
    """Rebuild the rotated CAD, verify cap indices, read the trace and compare component peaks."""
    report = reversing.read(folder / "pair.json")
    src = report["source"]
    p, t = b.Program(**src["program"]), b.Trial(**src["trial"])
    verify_request(src, p, t)
    mesh, mount = reversing.placement(p, t, src["flipped"])
    count = 1 if p.stagger is None else 2
    metrics = report["simulation"]
    phase = metrics.get("initial_phase_teeth", 0.0)
    pose = mesh.poses(0, phase, mount.span, mount.axial)
    variants = components(p, t)
    loaded = metrics["status"] != "unseated"
    files = {"geometry.npz", "pair.xyz", "pair.mol"}
    if loaded:
        files.add("motion.npy")
    if (
        report["version"] != "rotor-pair-v1"
        or src["study"] != "shaft-swap-v1"
        or src["cad"] != digest(parts.REFERENCE)
        or set(report["files"]) != files
        or any(digest(folder / k) != report["files"][k] for k in files)
        or src["reference_work_ev"] != t.reference_work
        or src["credit"] != reversing.check(p, t, metrics)
        or report["placement"] != asdict(mount)
        or report["operation"] != operation(t)
        or report["composition"] != dict(tandem.composition(mesh, mount), tracks=count)
        or not loaded
        and (report["trajectory_columns"] or "plane_loads" in src or "plane_sha256" in src)
        or report["state"] != ("loaded" if loaded else "unseated_registration")
        or not np.allclose(
            pose, report["initial_pose_rad_rad_angstrom_angstrom"], atol=1e-12, rtol=0
        )
    ):
        raise ValueError("Inconsistent shaft export")
    a, c = mesh.driver, mesh.follower
    expected = np.vstack([v.xyz for v in mesh.place(pose)])
    offset = len(a.atoms)
    with np.load(folder / "geometry.npz", allow_pickle=False) as z:
        source = []
        tracks = []
        for k, v, r in zip(("driver", "follower"), variants, (a, c), strict=True):
            n = len(v.part.atoms)
            if report[k] != describe(v, r, count):
                raise ValueError("Changed cut program")
            if any(
                not np.array_equal(z[k + "_" + col], getattr(v, col)) for col in ("removed", "caps")
            ):
                raise ValueError("Different cap provenance")
            source.append(np.tile(np.r_[v.retained, np.full(len(v.caps), -1)], count))
            tracks.append(np.repeat(np.arange(count), n))
        if (
            int(z["driver_count"]) != offset
            or not np.array_equal(z["source_index"], np.concatenate(source))
            or count > 1
            and not np.array_equal(z["track_index"], np.concatenate(tracks))
            or not np.array_equal(z["atomic_numbers"], np.r_[a.atoms.numbers, c.atoms.numbers])
            or not np.array_equal(z["bonds"], np.vstack([a.bonds, c.bonds + offset]))
            or not np.allclose(
                z["body_angstrom"], np.vstack([a.atoms.xyz, c.atoms.xyz]), rtol=0, atol=1e-9
            )
            or not np.allclose(z["positions_angstrom"], expected, rtol=0, atol=1e-9)
        ):
            raise ValueError("Different geometry or source indices")
    if loaded:
        path = folder / "track_forces_nn.npy"
        force = np.load(path, mmap_mode="r", allow_pickle=False)
        motion = np.load(folder / "motion.npy", mmap_mode="r", allow_pickle=False)
        if (
            digest(path) != src["plane_sha256"]
            or report["trajectory_columns"] != list(dynamics.COLUMNS)
            or motion.shape != (metrics["steps"] + 1, len(dynamics.COLUMNS))
            or not np.isfinite(motion).all()
            or not np.allclose(motion[0, 1:3], pose[:2], atol=1e-12, rtol=0)
            or force.shape != (len(motion), count, 3)
            or not np.allclose(
                motion[:, 0], np.arange(len(motion)) * metrics["dt_ps"], atol=1e-9, rtol=1e-10
            )
            or not np.isclose(
                motion[:, 9].max(), metrics["peak_reaction_nn"], atol=1e-9, rtol=1e-10
            )
            or not np.allclose(
                np.linalg.norm(force.sum(1), axis=1), motion[:, 9], atol=1e-8, rtol=1e-8
            )
        ):
            raise ValueError("Different plane loads")
        mount_report = peaks(force)
        for k, v in mount_report.items():
            if not np.allclose(src["plane_loads"][k], v, atol=1e-9, rtol=1e-10):
                raise ValueError("Different peak loads")
    return report, mesh, mount


def build(dest, program, spec, flipped=False, **info):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    info.setdefault("variant", "custom")
    info.setdefault("case", None)
    info.setdefault("mode", "rest" if spec.cold else "warm")
    verify_request(dict(info, flipped=flipped), program, spec)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "pair"
        path.mkdir()
        report = write(path, program, spec, flipped, info)
        check(path)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        path.rename(dest)
    return report
