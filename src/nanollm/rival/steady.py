"""Rerun an installation and one optional six-field edit under steady motor torque."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from atompile import resources
from atompile.fetch import atomic_json, digest
from nanollm import demo
from nanollm.gears import duty, joint, tandem, turn_live
from nanollm.transmission import torque

from . import bench, command, game, program, session

PANELS = ("test", "refine", "endurance")
CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")


def configure(p):
    p.add_argument(
        "dest",
        type=Path,
        help="New folder for launch results, site coordinates, bonds and sampled motion",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument(
        "--request",
        type=Path,
        help="Machine and installation in physical units, as in nanollm repair",
    )
    inputs.add_argument(
        "--example",
        type=Path,
        help="Take the opening and one action from a Motor Repair example or a saved motor_editor response",
    )
    p.add_argument(
        "--edit",
        metavar="DIGITS",
        help="Apply one 18-digit edit to the opening, e.g. 006000059005007000",
    )
    p.add_argument(
        "--panel",
        choices=PANELS,
        default="test",
        help="test uses 5 fs, refine uses 2.5 fs, endurance uses 5 fs and triple duration",
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)


def read_action(example):
    """Recover an action, never a saved score. Check the six greedy fields if present."""
    if not isinstance(example, dict) or not all(
        isinstance(example.get(k), list) and len(example[k]) == n
        for k, n in (("opening", 5), ("installation", 6), ("proposed", 5))
    ):
        raise ValueError("Expected a single response to a torque request")
    opening = game.Build(*example["opening"])
    stress = game.Installation(*example["installation"])
    if "manual_edit" in example:
        if "prediction" in example or "model" in example:
            raise ValueError("Ambiguous source of the edit")
        edit = program.Edit.parse(example["manual_edit"])
        kind = "recorded_manual"
    else:
        prediction = example.get("prediction")
        if not isinstance(prediction, dict) or "probabilities" not in prediction:
            raise ValueError("Expected six distributions over the next field")
        edit = program.Edit.parse(prediction.get("code"))
        p = np.asarray(prediction["probabilities"])
        if (
            p.shape != (6, 61)
            or p.dtype.kind not in "fiu"
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1.0, rtol=1e-6, atol=1e-7)
            or any(
                row[~np.isin(np.arange(61), axis)].any()
                for row, axis in zip(p, program.domains(), strict=True)
            )
            or tuple(p.argmax(axis=1)) != edit.values
        ):
            raise ValueError("Invalid probabilities or different greedy action")
        kind = "recorded_greedy"
    if edit.apply(opening) != game.Build(*example["proposed"]):
        raise ValueError("Recorded action describes another assembly")
    return opening, stress, edit, kind


def nearest(left, right, scale):
    """Minimize r/sigma across species pairs. The shortest absolute pair can be different."""
    best = None
    for b in (1, 6):
        js = np.flatnonzero(right.numbers == b)
        if not len(js):
            continue
        distance, order = cKDTree(right.xyz[js]).query(left.xyz)
        sigma = (3.4 - 0.375 * ((left.numbers == 1).astype(int) + int(b == 1))) * scale
        i = int(np.argmin(distance / sigma))
        j = int(js[order[i]])
        reduced = float(distance[i] / sigma[i])
        if best is None or reduced < best["r_over_sigma"]:
            best = dict(
                driver_index=i,
                follower_index=len(left) + j,
                driver_z=int(left.numbers[i]),
                follower_z=b,
                distance_angstrom=float(distance[i]),
                sigma_angstrom=float(sigma[i]),
                r_over_sigma=reduced,
                delta_angstrom=(right.xyz[j] - left.xyz[i]).tolist(),
            )
    return best


def motion(mesh, result, trace):
    """Retain a regular time grid and all four extrema used to audit a launch."""
    if trace is None:
        if result["status"] != "unseated":
            raise ValueError("Missing trajectory")
        return None, None
    end = result["steps"]
    if trace.shape != (end + 1, len(torque.COLUMNS)) or not np.isfinite(trace).all():
        raise ValueError("Invalid trajectory")
    peak = int(np.argmax((trace[:, 7:10] ** 2).sum(axis=1)))
    closest = int(trace[:, 12].argmin())
    extremes = {
        peak,
        closest,
        int(abs(trace[:, 13]).argmax()),
        int(abs(trace[:, 3]).argmax()),
        end // 2,
        end,
    }
    n = result["requested_steps"]
    intervals = 64 * result["pitches"]
    keep = sorted(
        extremes | {k * n // intervals for k in range(intervals + 1) if k * n // intervals <= end}
    )
    # Cross-check the closest pair and the largest load independently of the trajectory list.
    span = result["span_angstrom"]
    axial = result["axial_angstrom"]
    scale = result["request"]["scale"]
    z = trace[[closest, peak]]
    poses = np.column_stack((z[:, 1:3], np.tile([span, axial], (2, 1))))
    contact = mesh.contacts(poses, scale=scale)
    if not np.allclose(contact[:, [0, 1, 2, 3, 4, 5, 7]], z[:, 6:13], rtol=5e-10, atol=5e-9):
        raise ValueError("The two contact evaluators disagree")
    pair = nearest(*mesh.place(poses[0]), scale)
    if pair is None or not math.isclose(
        min(pair["r_over_sigma"], 3.0),
        min(result["min_r_over_sigma"], 3.0),
        abs_tol=1e-10,
        rel_tol=1e-10,
    ):
        raise ValueError("Different closest pair distance")
    detail = dict(closest_step=closest, peak_load_step=peak, samples=len(keep), pair=pair)
    return detail, (np.asarray(keep, dtype=np.int64), trace[keep])


def simulate(pair, mount, case, panel):
    request = duty.Duty(
        (case["load_pn_nm"],),
        case["pitch_ps"],
        panel["dt"],
        game.settings()["duty"]["support"],
        case["start"],
        case["span_delta"],
        case["axial_delta"],
        case["scale"],
    )
    result, z = torque.run(
        pair, mount, request, pitches=panel["pitches"], cold=case["cold"], record=True
    )
    mesh, _, _, _ = duty.prepare(pair, mount, request)
    detail, samples = motion(mesh, result, z)
    return dict(result=result, inspection=detail), samples


def record(folder, build, stress, panel, pool):
    folder.mkdir()
    pair = joint.pair((build.driver, build.follower))
    mount = tandem.Mount(build.span, build.axial, build.clock)
    mesh, _ = game.placement(build, stress)
    jobs = [pool.submit(simulate, pair, mount, c, panel) for c in stress.trials()]
    a, b = mesh.driver, mesh.follower
    geometry = folder / "rotors.npz"
    n = len(a.atoms)
    np.savez_compressed(
        geometry,
        atomic_numbers=np.r_[a.atoms.numbers, b.atoms.numbers],
        driver_count=np.asarray(n),
        local_angstrom=np.vstack((a.atoms.xyz, b.atoms.xyz)),
        bonds=np.vstack((a.bonds, b.bonds + n)),
    )
    runs = {}
    for name, task in zip(CASES, jobs, strict=True):
        row, arrays = task.result()
        if arrays is not None:
            path = folder / (name + ".npz")
            np.savez_compressed(path, steps=arrays[0], motion=arrays[1])
            row["inspection"]["sha256"] = digest(path)
        runs[name] = row
    metrics = [v["result"] for v in runs.values()]
    return dict(
        machine=bench.brief(build, stress)["machine"],
        score=game.grade(metrics),
        passes=sum(m["admissible"] for m in metrics),
        sites=len(a.atoms) + len(b.atoms),
        bonds=len(a.bonds) + len(b.bonds),
        geometry_sha256=digest(geometry),
        cases=runs,
    )


def worker():
    session.configure()
    from . import clearance

    packet = json.load(sys.stdin)
    dest = Path(packet["output"])
    dest.mkdir()
    opening = game.Build(*packet["build"])
    stress = game.Installation(*packet["installation"])
    mode = packet["panel"]
    panel = game.settings()[mode]
    edit = program.Edit.parse(packet["edit"]) if packet["edit"] is not None else None
    candidate = opening if edit is None else edit.apply(opening)
    report = dict(
        protocol=game.PIN,
        version="nanollm-steady-v1",
        binary_sha256=digest(torque.LIBRARY),
        panel=mode,
        max_dt_ps=panel["dt"],
        pitches=panel["pitches"],
        source=packet["source"],
        edit=packet["edit"],
        installation=bench.brief(opening, stress)["installation"],
        normalized=stress.vector,
        columns=torque.COLUMNS,
    )
    designs = {"opening": opening}
    if candidate != opening:
        designs["proposed"] = candidate
    report["unchanged"] = edit is not None and opening == candidate
    with ThreadPoolExecutor(max_workers=packet["workers"]) as pool:
        for key, machine in designs.items():
            atomic_json(dest / (key + ".json"), bench.brief(machine, stress))
            report[key] = record(dest / key, machine, stress, panel, pool)
    shutil.copyfile(resources.MOORE_NOTICE, dest / resources.MOORE_NOTICE.name)
    atomic_json(dest / "result.json", report)
    clearance.write(dest, report, dest / "contact.html")


def request(args):
    session.configure()
    if args.example:
        if args.edit is not None:
            raise ValueError("A recorded response supplies its own edit")
        start, stress, edit, kind = read_action(command.read(args.example))
        path = args.example
    else:
        path = args.request or resources.DRIVE_PREVIEW.parents[2] / "examples/briefs/repair.json"
        start, stress = bench.request(command.read(path))
        edit = program.Edit.parse(args.edit) if args.edit is not None else None
        kind = "manual" if edit is not None else "installation"
    return dict(
        build=start.program,
        installation=stress.vector,
        edit=str(edit) if edit is not None else None,
        source=dict(kind=kind, sha256=digest(path)),
        workers=args.workers,
        panel=args.panel,
    )


def show(result):
    print(
        f"Constant torque, {result['pitches']} nominal pitches, max {result['max_dt_ps'] * 1000:g} fs"
    )
    if result["source"]["kind"].startswith("recorded"):
        print("Reused the recorded action. All measurements below are new.")
    if result["unchanged"]:
        print("The edit kept the opening machine. Both use the same measurements.")
    for k in ("opening", "proposed"):
        if k not in result:
            continue
        v = result[k]
        print(f"{k} {v['passes']}/4 passed, score {v['score']:.6f}, {v['sites']} atoms")
        for name, row in v["cases"].items():
            m = row["result"]
            text = ", ".join(m["failures"]) or "passed"
            if m["status"] != "unseated":
                text += f"   speed {m['throughput']:.4g}x" if m["throughput"] is not None else ""
                text += f"   support {m['peak_reaction_nn']:.4g} nN   r/sigma {m['min_r_over_sigma']:.5g}"
            print(f"  {name:<14} {text}")


def prepare(work):
    """Stage the steady motor without changing the pinned fixed-speed simulator."""
    session.configure()
    src = resources.DRIVE_PREVIEW.parents[2]
    demo.kernels(work, steady=True)
    for file in (
        *[resources.DRIVE_PREVIEW.with_name(k + ".mmp.gz") for k in joint.KEYS],
        resources.MOORE_NOTICE,
        src / turn_live.RECIPES,
        game.CONFIG,
    ):
        target = work / file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)


def run(args):
    dest = args.dest
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output folder")
    packet = request(args)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp, TemporaryDirectory() as scratch:
        work = Path(scratch)
        prepare(work)
        folder = Path(tmp).resolve() / "run"
        child = "import sys;sys.path.insert(0,'.');from nanollm.rival.steady import worker;worker()"
        subprocess.run(
            [sys.executable, "-I", "-B", "-c", child],
            input=json.dumps(dict(packet, output=str(folder)), allow_nan=False),
            text=True,
            check=True,
            cwd=work,
            env=dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        result = command.read(folder / "result.json")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Destination became occupied")
        folder.rename(dest)
    show(result)
    print("Launch results", dest / "result.json")
    print("Closest contact", dest / "contact.html")
