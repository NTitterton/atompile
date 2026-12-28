"""Export one rigid hydrocarbon transmission and run eight physical starts offline."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from atompile import resources
from atompile.fetch import atomic_json, digest
from nanollm.gears import duty, joint, kinetic, tandem, turn_live
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN
from nanollm.rival import bench, command, game, session, steady
from nanollm.transmission import torque

from . import tooth_rows as rows

PANELS = ("test", "refine", "endurance")
FIELDS = ("s8_mask", "h16_mask", "span", "axial", "clock")
COLUMNS = (
    "time_ps",
    "driver_rad",
    "follower_rad",
    "follower_rad_ps",
    "phase_teeth",
    "min_r_over_sigma",
    "reaction_nn",
)
# Fixed Torque, test installation zero. Retain full precision for chaotic trajectories.
EXAMPLE = (
    4,
    0.026318219942270904,
    -0.7159082474271483,
    -0.6546241361655483,
    -0.22309604933202887,
    -0.5380038221377821,
)
MACHINE = (0, 963, 81.5, -5.75, 5)


ROLES = ("new", "catalog", "mount", "model", "known", "opening", "ancestor", "recut", "remount")
SIZES = dict(test=192, refine=24, endurance=32)


def panel_request(db, role, panel, number):
    """Use the committed hardware and measured installation, without reading solution trajectories."""
    if (
        role not in ROLES
        or panel not in SIZES
        or type(number) is not int
        or not 0 <= number < SIZES[panel]
    ):
        raise ValueError("Unknown design or installation for this panel")
    identifier = f"{panel}.{number:04}"
    matches = []
    for batch in db.batches("panels", "test"):
        matches.extend(
            r for r in batch.to_pylist() if r["id"] == identifier and role in r["labels"]
        )
    if len(matches) != 1:
        raise ValueError(f"Expected one {role} design for {identifier}")
    r = matches[0]
    counts = {kind: r[kind + "_passed"] for kind in rows.DRIVES}
    if (
        r["stage"] != panel
        or set(r["build"]) != set(FIELDS)
        or any(type(n) is not int or not 0 <= n <= 4 for n in counts.values())
        or sum(counts.values()) != r["passed"]
    ):
        raise ValueError("Inconsistent panel row")
    design = rows.Design(*(r["build"][k] for k in FIELDS))
    stress = game.Installation(**r["installation"])
    source = dict(
        kind="two-drives",
        manifest=db.sha256,
        id=identifier,
        role=role,
        candidate=r["candidate"],
        archived_passed=counts,
    )
    return design, stress, source


def published(args):
    from atompile import guide, tables
    from atompile.snapshot import Snapshot

    name = "two-drives"
    number = 0 if args.installation is None else args.installation
    if not 0 <= number < SIZES[args.panel]:
        raise ValueError(f"{args.panel} installation must be 0 to {SIZES[args.panel] - 1}")
    root = args.tables or tables.DEFAULT
    editions = guide.read()["editions"]
    if name not in editions:
        raise ValueError("Use the AtomPile release containing Two Drives")
    if args.download:
        tables.obtain(name, tables=[("panels", "test")], out=root, limit_mb=2)
    if not (root / name / "manifest.json").is_file():
        raise ValueError("Missing Two Drives panels. Supply --download or --tables DIRECTORY")
    db = Snapshot(root / name, sha256=editions[name]["manifest"])
    if args.selector is None:
        return panel_request(db, args.role, args.panel, number)
    from atompile import selector_results

    choice = selector_results.assignment(selector_results.load(), args.selector, number // 4)
    design, stress, source = panel_request(db, choice["roles"][0], args.panel, number)
    if design.vector != [choice["machine"][k] for k in FIELDS]:
        raise ValueError("Different selected and measured hardware")
    return design, stress, dict(source, selector=choice)


def configure(parser):
    parser.add_argument("dest", type=Path, help="New directory for the machine and measurements")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--request", type=Path, help="Use a repair brief or a saved two-drive request"
    )
    inputs.add_argument("--role", choices=ROLES, help="Use a published Two Drives design")
    inputs.add_argument(
        "--selector",
        choices=("base", "supervised", "direct", "league", "fixed"),
        help="Use the recorded machine for this group of four from the drive selector",
    )
    parser.add_argument(
        "--installation",
        type=int,
        help="Zero-based panel index with --role or --selector (default 0)",
    )
    parser.add_argument("--tables", type=Path, help="Parent of the two-drives dataset folder")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public panels (2 MB shard limit)",
    )
    parser.add_argument(
        "--rows",
        nargs=2,
        type=int,
        metavar=("S8_MASK", "H16_MASK"),
        help="Use two canonical carbon row masks in place of the current teeth",
    )
    parser.add_argument("--span", type=float, help="Shaft spacing in Å (79 to 83.6)")
    parser.add_argument("--axial", type=float, help="Axial displacement in Å (−6.9 to 6.9)")
    parser.add_argument("--clock", type=int, help="Follower registration in teeth (0 to 15)")
    parser.add_argument(
        "--panel", choices=PANELS, default="test", help="5 fs, 2.5 fs or three times the duration"
    )
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))


def brief(design, stress):
    reference = game.openings()[0]
    return dict(
        machine=dict(zip(FIELDS, design.vector, strict=True)),
        installation=bench.brief(reference, stress)["installation"],
        normalized=stress.vector,
    )


def request(value):
    session.configure()
    if not isinstance(value, dict) or not isinstance(value.get("machine"), dict):
        raise ValueError("Expected a machine and a physical installation")
    machine = value["machine"]
    if set(machine) != set(FIELDS):
        original, stress = bench.request(value)
        return rows.Design.from_build(original), stress
    if set(value) - {"machine", "installation", "normalized"} or "installation" not in value:
        raise ValueError("Unexpected request fields")
    design = rows.Design(*(machine[k] for k in FIELDS))
    # Use the existing unit conversions. No masks are interpreted as legacy cut IDs.
    dummy = bench.brief(game.openings()[0], game.Installation(0, *([0.0] * 5)))
    dummy["installation"] = value["installation"]
    _, stress = bench.request(dummy)
    if "normalized" in value:
        vector = value["normalized"]
        if not isinstance(vector, list) or len(vector) != 6:
            raise ValueError("Expected six normalized installation fields")
        stress = game.Installation(*vector)
        if brief(design, stress)["installation"] != value["installation"]:
            raise ValueError("Normalized and physical conditions disagree")
    return design, stress


def choose(args):
    session.configure()
    if (
        args.role is None
        and args.selector is None
        and (args.installation is not None or args.tables is not None or args.download)
    ):
        raise ValueError("--installation, --tables and --download require --role or --selector")
    if args.role is not None or args.selector is not None:
        design, stress, source = published(args)
    elif args.request is not None:
        design, stress = request(command.read(args.request))
        source = dict(kind="file", sha256=digest(args.request))
    else:
        design = rows.Design(*MACHINE)
        stress = game.Installation(*EXAMPLE)
        source = dict(kind="fixed-torque", role="trained", installation=0)
    edits = {
        name: getattr(args, name)
        for name in ("span", "axial", "clock")
        if getattr(args, name) is not None
    }
    if args.rows:
        edits.update(s8=args.rows[0], h16=args.rows[1])
    return dict(
        machine=replace(design, **edits).vector,
        installation=stress.vector,
        panel=args.panel,
        workers=args.workers,
        source=dict(**source, original=design.vector),
    )


def prescribed(mesh, mount, case, spec):
    """Keep the trajectory used by tandem.evaluate for physical replay."""
    installed = mount.shift(case["span_delta"], case["axial_delta"])
    try:
        motion = tandem.run(
            mesh,
            installed,
            load_pn_nm=case["load_pn_nm"],
            pitch_ps=case["pitch_ps"],
            pitches=spec["pitches"],
            dt=spec["dt"],
            cold=case["cold"],
            scale=case["scale"],
        )
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        return dict(
            status="unseated",
            reason=str(exc),
            admissible=False,
            accurate=False,
            utility=-1.0,
            steps=0,
            failed=["unseated"],
            credit=0.0,
        ), None
    v = motion.metrics
    obs = {
        k: np.asarray(x if x is not None else np.nan)
        for k, x in v.items()
        if k not in ("mesh", "status")
    }
    n = math.ceil(case["pitch_ps"] * (spec["pitches"] + 0.5 * case["cold"]) / spec["dt"])
    obs.update(
        state=np.asarray(kinetic.STATES.index(v["status"])), completion=np.asarray(v["steps"] / n)
    )
    goal = SimpleNamespace(**game.settings()["duty"])
    utility, ok, accurate = kinetic.assess(obs, goal.support, goal.goal)
    v.update(admissible=bool(ok), accurate=bool(accurate), utility=float(utility))
    failed = turn_live.failures(v, goal)
    return dict(**v, failed=failed, credit=0.0 if failed else v["delivery_fraction"]), motion.trace


def sample(mesh, case, spec, drive, result, trace):
    """Sample plotted angles and preserve the true extrema, even on early stops."""
    if trace is None:
        if result["status"] != "unseated":
            raise ValueError("Missing launch history")
        return None, None
    if len(trace) != result["steps"] + 1 or not np.isfinite(trace).all():
        raise ValueError("Truncated launch history")
    if drive == "speed":
        cols = [0, 1, 2, 3, 4, 8]
        reaction = trace[:, 9]
    else:
        cols = [0, 1, 2, 4, 13, 12]
        reaction = np.linalg.norm(trace[:, 7:10], axis=1) * EV_PER_ANGSTROM_TO_NN
    end = len(trace) - 1
    closest = int(trace[:, cols[5]].argmin())
    largest = int(reaction.argmax())
    phase = int(np.abs(trace[:, cols[4]]).argmax())
    count = spec["pitches"] * 64
    grid = np.unique(
        np.r_[np.arange(count + 1) * end // count, [closest, largest, phase, end // 2]]
    )
    motion = np.column_stack([trace[grid][:, cols], reaction[grid]])
    if not math.isclose(
        float(motion[:, 5].min()), result["min_r_over_sigma"], abs_tol=1e-10
    ) or not math.isclose(float(motion[:, 6].max()), result["peak_reaction_nn"], abs_tol=1e-10):
        raise ValueError("A contact extremum was lost")
    poses = np.column_stack(
        [
            motion[:, 1:3],
            np.full(len(grid), result["span_angstrom"]),
            np.full(len(grid), result["axial_angstrom"]),
        ]
    )
    contacts = mesh.contacts(poses, scale=case["scale"])
    loads = np.linalg.norm(contacts[:, 1:4], axis=1) * EV_PER_ANGSTROM_TO_NN
    if not np.allclose(contacts[:, 7], motion[:, 5], rtol=1e-9, atol=1e-9) or not np.allclose(
        loads, motion[:, 6], rtol=1e-9, atol=1e-8
    ):
        raise ValueError("Sampled contacts did not replay")
    pair = steady.nearest(*mesh.place(poses[int(np.searchsorted(grid, closest))]), case["scale"])
    if not pair or not math.isclose(
        min(pair["r_over_sigma"], 3.0),
        min(result["min_r_over_sigma"], 3.0),
        abs_tol=1e-10,
        rel_tol=1e-10,
    ):
        raise ValueError("Different closest atoms")
    return dict(closest=closest, largest=largest, phase=phase, pair=pair), dict(
        steps=grid, motion=motion
    )


def launch(folder, design, case, spec, drive, label):
    pair, mount, req = rows.setup(design, case, spec)
    mesh, adjusted = rows.speed_mesh(pair, mount, req)
    if drive == "torque":
        result, trace = torque.run(
            pair, mount, req, pitches=spec["pitches"], cold=case["cold"], record=True
        )
    elif drive == "speed":
        result, trace = prescribed(mesh, adjusted, case, spec)
    else:
        raise ValueError("Unknown drive")
    rows.check(design, case, spec, drive, result)
    detail, arrays = sample(mesh, case, spec, drive, result, trace)
    if arrays is not None:
        target = folder / f"{drive}-{label}.npz"
        np.savez_compressed(target, **arrays)
        detail.update(file=target.name, sha256=digest(target), frames=len(arrays["steps"]))
    return dict(result=result, inspection=detail)


def drawing(folder, design, stress, spec):
    pair, mount, req = rows.setup(design, stress.trials()[0], spec)
    mesh, span, axial, clock = duty.prepare(pair, mount, req)
    a, b = mesh.driver, mesh.follower
    n = len(a.atoms)
    file = folder / "rotors.npz"
    np.savez_compressed(
        file,
        atomic_numbers=np.r_[a.atoms.numbers, b.atoms.numbers],
        driver_count=np.asarray(n),
        local_angstrom=np.vstack([a.atoms.xyz, b.atoms.xyz]),
        bonds=np.vstack((a.bonds, b.bonds + n)),
    )
    return dict(
        sha256=digest(file),
        sites=n + len(b.atoms),
        bonds=len(a.bonds) + len(b.bonds),
        driver_sites=n,
        span_angstrom=span,
        axial_angstrom=axial,
        clock=clock,
        sources={k: turn_live.CAD[k] for k in joint.KEYS},
        removed_rows=[list(rows.recipe(m)) for m in design.masks],
    )


def record(folder, packet):
    design = rows.Design(*packet["machine"])
    stress = game.Installation(*packet["installation"])
    settings = game.settings()[packet["panel"]]
    spec = dict(pitches=settings["pitches"], dt=settings["dt"])
    folder.mkdir()
    geometry = drawing(folder, design, stress, spec)
    with ThreadPoolExecutor(max_workers=packet["workers"]) as pool:
        tasks = {
            drive: {
                label: pool.submit(launch, folder, design, case, spec, drive, label)
                for label, case in zip(steady.CASES, stress.trials(), strict=True)
            }
            for drive in rows.DRIVES
        }
        runs = {k: {s: job.result() for s, job in group.items()} for k, group in tasks.items()}
    results = {k: [t["result"] for t in group.values()] for k, group in runs.items()}
    passed = {k: sum(v["admissible"] for v in group) for k, group in results.items()}
    score, work = rows.score(results)
    request = brief(design, stress)
    report = dict(
        version="nanollm-two-drives-v1",
        protocol=game.PIN,
        source=packet["source"],
        request=request,
        panel=packet["panel"],
        mode=spec,
        geometry=geometry,
        passed=passed,
        score=score,
        work_tiebreak=work,
        columns=COLUMNS,
        runs=runs,
    )
    shutil.copyfile(resources.MOORE_NOTICE, folder / resources.MOORE_NOTICE.name)
    atomic_json(folder / "request.json", request)
    atomic_json(folder / "result.json", report)
    return report


def worker():
    session.configure()
    packet = json.load(sys.stdin)
    from . import drive_view

    directory = Path(packet["output"])
    result = record(directory, packet)
    drive_view.write(directory, result, directory / "drives.html")


def run(args):
    dest = args.dest
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use an empty path for the new results")
    packet = choose(args)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp, TemporaryDirectory() as scratch:
        work = Path(scratch)
        steady.prepare(work)
        folder = Path(tmp).resolve() / "measurements"
        child = "import sys;sys.path.insert(0,'.');from nanollm.workshop.drive_replay import worker;worker()"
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
                MKL_NUM_THREADS="1",
            ),
        )
        report = command.read(folder / "result.json")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Output directory became occupied")
        folder.rename(dest)
    print(
        f"S8 and H16   {report['geometry']['sites']:,} atoms   {report['geometry']['bonds']:,} bonds"
    )
    source = report["source"]
    if source["kind"] == "two-drives":
        if "selector" in source:
            pick = source["selector"]
            print(f"Selector  {pick['policy']}    group {pick['group']}    action {pick['action']}")
        passes = source["archived_passed"]
        print(
            f"Archive   {source['id']}   {source['role']}   {passes['speed']}/4 at speed   {passes['torque']}/4 with torque"
        )
        print(
            "Fresh simulation"
            if source["original"] == packet["machine"]
            else "Fresh simulation after your edits"
        )
    for key, label in (("speed", "Prescribed speed"), ("torque", "Steady torque")):
        print(f"{label:18} {report['passed'][key]}/4 passed")
        for name in steady.CASES:
            result = report["runs"][key][name]["result"]
            faults = result["failed" if key == "speed" else "failures"]
            print(f"  {name:16} {', '.join(faults) or 'passed'}")
    print(f"Combined score     {report['score']:.5f}")
    print("Compare both drives", dest / "drives.html")
    print("Measurements", dest / "result.json")
    print("Reuse with --request", dest / "request.json")
