"""Export the actual atoms at one sampled integration step of nanollm drives."""

from __future__ import annotations

import math
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np

from atompile import resources
from atompile.fetch import atomic_json, digest
from nanollm.gears import duty, exchange, joint, turn_live
from nanollm.rival import command, game, steady

from . import drive_replay as live
from . import drive_view
from . import tooth_rows as rows

EVENTS = ("initial", "final", "closest", "largest", "phase")


def configure(p):
    p.add_argument("source", type=Path, help="A directory produced by nanollm drives")
    p.add_argument("dest", type=Path, help="New directory for the atomic coordinates and bonds")
    p.add_argument("--drive", choices=rows.DRIVES, default="torque", help="Default is torque")
    p.add_argument(
        "--case", choices=steady.CASES, default="cold_reverse", help="Default is cold_reverse"
    )
    which = p.add_mutually_exclusive_group()
    which.add_argument(
        "--at",
        choices=EVENTS,
        help="Choose the first or last step, minimum r/σ (closest, default), peak reaction (largest) or largest absolute tooth phase error (phase)",
    )
    which.add_argument("--step", type=int, help="Exact saved integration step, starting at zero")


def archive(path, sha, keys):
    """Read only the small, fixed arrays from a local drives recording."""
    if path.stat().st_size > 2_000_000 or digest(path) != sha:
        raise ValueError(f"Changed or oversized recording in {path.name}")
    with ZipFile(path) as raw:
        members = raw.infolist()
        if (
            sorted(i.filename for i in members) != sorted(k + ".npy" for k in keys)
            or sum(i.file_size for i in members) > 2_000_000
        ):
            raise ValueError(f"Unexpected arrays in {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return [data[k] for k in keys]


def rotors(folder, design, mode, case, g):
    machine, mount, request = rows.setup(design, case, mode)
    mesh, span, axial, clock = duty.prepare(machine, mount, request)
    a, b = mesh.driver, mesh.follower
    n = len(a.atoms)
    z, xyz, bonds, split = archive(
        folder / "rotors.npz",
        g["sha256"],
        ("atomic_numbers", "local_angstrom", "bonds", "driver_count"),
    )
    if (
        split.shape != ()
        or split.dtype.kind not in "iu"
        or split.item() != n
        or n != g["driver_sites"]
        or len(z) != g["sites"]
        or len(bonds) != g["bonds"]
        or [span, axial, clock] != [g["span_angstrom"], g["axial_angstrom"], g["clock"]]
        or g["removed_rows"] != [list(rows.recipe(m)) for m in design.masks]
        or g["sources"] != {k: turn_live.CAD[k] for k in joint.KEYS}
        or z.dtype.kind not in "iu"
        or not np.array_equal(z, np.r_[a.atoms.numbers, b.atoms.numbers])
        or bonds.dtype.kind not in "iu"
        or not np.array_equal(bonds, np.vstack((a.bonds, b.bonds + n)))
        or xyz.shape != (len(z), 3)
        or xyz.dtype.type != np.float64
        or not np.allclose(xyz, np.vstack((a.atoms.xyz, b.atoms.xyz)), rtol=0, atol=1e-10)
    ):
        raise ValueError("Installed rotors disagree with the carbon cuts or mounting")
    # Retain the original double-precision coordinates, including the starting tooth.
    mesh = replace(
        mesh,
        driver=replace(a, atoms=replace(a.atoms, xyz=xyz[:n])),
        follower=replace(b, atoms=replace(b.atoms, xyz=xyz[n:])),
    )
    return mesh, (xyz, z, n, bonds)


def select(folder, args, report):
    if args.drive not in rows.DRIVES or args.case not in steady.CASES:
        raise ValueError("Unknown drive or launch")
    if (
        report["version"] != "nanollm-two-drives-v1"
        or report["protocol"] != game.PIN
        or report["panel"] not in live.PANELS
        or tuple(report["columns"]) != live.COLUMNS
        or command.read(folder / "request.json") != report["request"]
    ):
        raise ValueError("Unexpected drives format, protocol or request")
    design, stress = live.request(report["request"])
    expected = game.settings()[report["panel"]]
    mode = report["mode"]
    if (
        mode != {k: expected[k] for k in ("pitches", "dt")}
        or live.brief(design, stress) != report["request"]
    ):
        raise ValueError("Changed simulation settings or physical installation")
    case = stress.trials()[steady.CASES.index(args.case)]
    row = report["runs"][args.drive][args.case]
    result, info = row["result"], row["inspection"]
    if info is None or result["status"] == "unseated":
        raise ValueError("No seated trajectory for this start. Choose another case or drive")
    rows.check(design, case, mode, args.drive, result)
    mesh, arrays = rotors(folder, design, mode, case, report["geometry"])
    file = f"{args.drive}-{args.case}.npz"
    if info["file"] != file:
        raise ValueError("Unexpected motion filename")
    steps, motion = archive(folder / file, info["sha256"], ("steps", "motion"))
    if (
        steps.ndim != 1
        or steps.dtype.kind != "i"
        or not 1 <= len(steps) <= mode["pitches"] * 64 + 5
        or motion.dtype.type != np.float64
        or motion.shape != (len(steps), len(live.COLUMNS))
    ):
        raise ValueError("Unexpected step or motion array")
    # Validate time ordering, verdict, extrema and atom identity using the replay checks.
    drive_view.observation(folder, args.drive, args.case, row, *arrays)
    if args.step is None:
        event = args.at or "closest"
        step = {"initial": 0, "final": result["steps"], **{k: info[k] for k in EVENTS[2:]}}[event]
    else:
        event, step = "step", args.step
    index = int(np.searchsorted(steps, step))
    if index == len(steps) or steps[index] != step:
        nearby = ", ".join(map(str, steps[max(0, index - 1) : index + 1]))
        raise ValueError(f"Step {step} was not saved. Nearby recorded steps include {nearby}")
    measurement = dict(zip(live.COLUMNS, motion[index].tolist(), strict=True))
    pose = [
        measurement["driver_rad"],
        measurement["follower_rad"],
        result["span_angstrom"],
        result["axial_angstrom"],
    ]
    contact = steady.nearest(*mesh.place(pose), case["scale"])
    if not contact or not math.isclose(
        min(3.0, contact["r_over_sigma"]),
        min(3.0, measurement["min_r_over_sigma"]),
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ValueError("The selected coordinates do not reproduce the recorded clearance")
    for key in ("driver", "follower"):
        contact[key + "_mol_id"] = contact[key + "_index"] + 1
    variants = tuple(rows.variant(k, m) for k, m in zip(joint.KEYS, design.masks, strict=True))
    record = dict(
        version="nanollm-drive-pose-v1",
        protocol=game.PIN,
        source_sha256={
            "result.json": digest(folder / "result.json"),
            "request.json": digest(folder / "request.json"),
            "rotors.npz": report["geometry"]["sha256"],
            file: info["sha256"],
        },
        request=report["request"],
        panel=report["panel"],
        mode=mode,
        drive=args.drive,
        case=args.case,
        event=event,
        step=step,
        last_step=result["steps"],
        status=result["status"],
        passed=result["admissible"],
        failures=result["failures" if args.drive == "torque" else "failed"],
        measurement=measurement,
        nearest=contact,
        geometry=report["geometry"],
        driver=variants[0].manifest(),
        follower=variants[1].manifest(),
        assumptions=["rigid C/H rotors", "fixed parallel axes", "no geometry relaxation"],
    )
    return record, mesh, pose, variants


def run(args):
    dest = args.dest
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new directory for the atoms and bonds")
    try:
        report = command.read(args.source / "result.json")
        record, mesh, pose, variants = select(args.source, args, report)
    except (BadZipFile, EOFError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Incomplete or malformed drives recording") from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "pose"
        folder.mkdir()
        files = exchange.write_geometry(folder, mesh, pose, variants)
        license_name = resources.MOORE_NOTICE.name
        shutil.copyfile(resources.MOORE_NOTICE, folder / license_name)
        atomic_json(folder / "request.json", record["request"])
        files.update({name: digest(folder / name) for name in ("request.json", license_name)})
        atomic_json(folder / "pose.json", dict(**record, files=files))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Output directory became occupied")
        folder.rename(dest)
    pair = record["nearest"]
    print(
        f"{args.drive} {args.case}   step {record['step']} of {record['last_step']}   {record['measurement']['time_ps']:.8g} ps"
    )
    print(
        f"Closest by r/σ   MOL atoms {pair['driver_mol_id']} and {pair['follower_mol_id']}   {pair['distance_angstrom']:.6f} Å   r/σ {pair['r_over_sigma']:.6f}"
    )
    print("Launch", ", ".join(record["failures"]) or "passed")
    print("Atoms and bonds", dest / "pair.mol")
    print("Measurements", dest / "pose.json")
