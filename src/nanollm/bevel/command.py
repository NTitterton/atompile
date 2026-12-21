"""Build and measure a mounting on the bundled right-angle gears."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import resources
from atompile.fetch import atomic_json, digest
from nanollm import reference

from . import contact, dynamics, geometry, motor, service, shafts, study, view

PLAN = resources.SOURCES.parent / "configs" / "bevel.json"
MOTOR_PLAN = PLAN.with_name("bevel-motor.json")
MOTOR_PIN = "5bf7773f8b514b37680e7c4cc307ae1a3599169d901ce069de100cd47d993075"
MOTOR_COLUMNS = ("input_rad_ps", "motor_torque_ev")
COLUMNS = (
    "time_ps",
    "input_rad",
    "output_rad",
    "output_rad_ps",
    "load_work_ev",
    "potential_ev",
    "input_interaction_torque_ev",
    "output_interaction_torque_ev",
    "mesh_r_over_sigma",
    *(f"mesh_{k}_ev_a" for k in "xyz"),
    *(f"drive_tube_frame_{k}_ev_a" for k in "xyz"),
    *(f"output_tube_frame_{k}_ev_a" for k in "xyz"),
    "mesh_ev",
    "drive_bearing_ev",
    "output_bearing_ev",
    "drive_bearing_torque_ev",
    "output_bearing_torque_ev",
    "mesh_closest_angstrom",
)


def settings():
    if digest(PLAN) != study.PIN:
        raise ValueError("Expected the locked scoring rules")
    return json.loads(PLAN.read_bytes())


def initial(path, d, start):
    body = geometry.assembly()
    x = d.positions(start * geometry.PITCH)
    with (path / "start.xyz").open("x") as f:
        print(len(x), file=f)
        print("Right-angle launch in angstroms, original CAD atom order", file=f)
        for z, (a, b, c) in zip(body.numbers, x, strict=True):
            print(f"{'C' if z == 6 else 'H'} {a:.9f} {b:.9f} {c:.9f}", file=f)
    offsets = body.offsets(d.mount)
    np.savez_compressed(
        path / "assembly.npz",
        atomic_numbers=body.numbers,
        positions_angstrom=x,
        bonds=body.bonds,
        component=body.chunks,
        axes=np.array([body.drive.axis, body.output.axis]),
        centers_angstrom=np.array(
            [body.drive.center + offsets[0], body.output.center + offsets[1]]
        ),
    )
    shutil.copyfile(resources.MOORE_NOTICE, path / resources.MOORE_NOTICE.name)


def controller(name):
    if name == "prescribed":
        return None
    if digest(MOTOR_PLAN) != MOTOR_PIN:
        raise ValueError("Changed motor presets")
    cfg = json.loads(MOTOR_PLAN.read_bytes())
    presets = {**cfg["examples"]["settings"], **cfg["controllers"]}
    if cfg["base"] != study.PIN or name not in presets:
        raise ValueError("Unknown motor setting")
    return motor.Motor(*presets[name])


def measure(destination, design, trial, *, both=True, refine=False, progress=False, drive=None):
    target = Path(destination)
    if target.is_symlink() or target.exists():
        raise FileExistsError("Choose a new output folder")
    plan = settings()
    if drive is not None and not isinstance(drive, motor.Motor):
        raise ValueError("Expected finite motor settings")
    body = geometry.assembly()
    body.meshing(design.mount)
    support = shafts.load()
    steps = [trial.dt, trial.dt / 2] if refine else [trial.dt]
    cases = [
        replace(trial, load=sign * trial.load, dt=step)
        for step in steps
        for sign in ((1, -1) if both else (1,))
    ]
    target.parent.mkdir(exist_ok=True, parents=True)
    runs = []
    with TemporaryDirectory(dir=target.parent) as scratch:
        root = Path(scratch) / "results"
        root.mkdir()
        initial(root, design, trial.start)
        for i, condition in enumerate(cases):
            if progress:
                print(
                    f"Launch {i + 1}/{len(cases)}   {condition.load:+g} pN nm   {condition.dt * 1000:g} fs",
                    file=sys.stderr,
                    flush=True,
                )
            if drive is None:
                sim = dynamics.solve(design, condition, support)
                row = service.grade(dynamics.summarize(sim), plan["gates"])
                columns = COLUMNS
                forces = dynamics.loads(sim)
            else:
                sim = motor.solve(design, condition, support, drive)
                row = motor.grade(motor.summarize(sim), plan["gates"])
                columns = (*COLUMNS, *MOTOR_COLUMNS)
                forces = motor.loads(sim)
            filename = f"launch-{i + 1}.npz"
            np.savez_compressed(
                root / filename,
                **dict(zip(columns, sim.trace.T, strict=True)),
                **{f"{name}_nn": f * dynamics.NN for name, f in forces.items()},
            )
            runs.append(dict(row, trace=filename))
        pairs = []
        if both:
            for i in range(0, len(runs), 2):
                a, b = runs[i : i + 2]
                pairs.append(
                    dict(
                        dt_ps=a["dt_ps"],
                        paired_service=float(service.utility(a["credit"], b["credit"])),
                    )
                )
        record = dict(
            source=geometry.PATH,
            revision=reference.REVISION,
            assembly=geometry.RAW,
            support=shafts.PIN,
            protocol=study.PIN,
            solver=digest(contact.SOURCE),
            gates=plan["gates"],
            geometry=body.summary(),
            mounted_clearance=body.separation(design.mount),
            design=asdict(design),
            launches=runs,
            paired=pairs,
            files={f.name: digest(f) for f in sorted(root.iterdir())},
        )
        if drive is not None:
            record["motor_source"] = digest(motor.SOURCE)
            record["motor_protocol"] = MOTOR_PIN
            record["travel_tolerance"] = 0.05
            record["motor"] = asdict(drive)
        view.render(view.session(root, "Installation", record), root / "drive.html")
        record["files"]["drive.html"] = digest(root / "drive.html")
        atomic_json(root / "result.json", record)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        root.rename(target)
    return record


def configure(p):
    p.add_argument("dest", type=Path, help="A new output directory")
    q = p.add_mutually_exclusive_group()
    q.add_argument("--original", action="store_true", help="Use the source positions")
    q.add_argument("--index", type=int, help="Study design number from 0 to 2591")
    p.add_argument("--drive", type=float, help="Drive shaft outward shift in Å, default 1.375")
    p.add_argument("--output", type=float, help="Output shaft outward shift in Å, default 1.375")
    p.add_argument("--lateral", type=float, help="Output lateral shift in Å")
    p.add_argument("--drive-tube", type=float, help="Drive tube rotation in turns")
    p.add_argument("--output-tube", type=float, help="Output tube rotation in turns")
    p.add_argument("--phase", type=float, default=0.0, help="Initial follower offset in teeth")
    p.add_argument("--start", type=float, default=0.0, help="Initial input angle in teeth")
    p.add_argument("--pitch-ps", type=float, default=36.0, help="Nominal time per tooth in ps")
    p.add_argument(
        "--load", type=float, default=810.0, help="Signed torque at target speed in pN nm"
    )
    p.add_argument(
        "--motor",
        choices=(
            "prescribed",
            "nominal",
            "fixed",
            "feedback",
            "limited",
            "slow",
            "inertia",
            "pilot_inertia",
        ),
        default="prescribed",
        help="Prescribed speed or a bounded torque controller",
    )
    p.add_argument(
        "--bias", type=float, help="Torque at target speed as a fraction of the nominal load"
    )
    p.add_argument("--gain", type=float, help="Motor gain on fractional speed error")
    p.add_argument("--cap", type=float, help="Maximum torque as a multiple of the nominal load")
    p.add_argument(
        "--inertia", type=float, help="Total input inertia relative to the bare shaft and gear"
    )
    p.add_argument(
        "--interval-ps", type=float, help="Sample the motor speed approximately this often, in ps"
    )
    p.add_argument("--single", action="store_true", help="Only try the requested direction")
    p.add_argument("--cold", action="store_true", help="Start both rotors from rest")
    p.add_argument("--pitches", type=int, default=8, help="Number of input teeth, 8 per turn")
    p.add_argument("--dt-fs", type=float, default=10.0, help="Maximum integration step in fs")
    p.add_argument("--refine", action="store_true", help="Repeat with half the maximum time step")
    p.add_argument("--json", action="store_true", help="Print all measurements")


def parse(args):
    cfg = settings()
    vals = (args.drive, args.output, args.lateral, args.output_tube, args.drive_tube)
    if (args.original or args.index is not None) and any(x is not None for x in vals):
        raise ValueError(
            "Choose an original or indexed design without overrides, or set its five parameters directly"
        )
    if args.index is not None:
        designs = study.designs(cfg)
        if not 0 <= args.index < len(designs):
            raise ValueError("Use indices 0 through 2591")
        d = study.candidate(cfg, designs[args.index], [0.0] * 4)
    else:
        base = cfg["original" if args.original else "reference"]
        a, b, lateral, out, drive = (
            float(y) if x is None else x for x, y in zip(vals, base, strict=True)
        )
        d = dynamics.Design(geometry.Mount(a, b, lateral), 0.0, drive, out)
    trial = dynamics.Run(
        args.pitch_ps, args.load, args.cold, args.dt_fs / 1000.0, args.pitches, args.start
    )
    return replace(d, phase=args.phase), trial


def choose_motor(args):
    drive = controller(args.motor)
    opts = dict(
        bias=args.bias,
        gain=args.gain,
        limit=args.cap,
        inertia=args.inertia,
        interval_ps=args.interval_ps,
    )
    opts = {k: v for k, v in opts.items() if v is not None}
    if not opts:
        return drive
    if drive is None:
        raise ValueError("Set --motor feedback or another torque preset to override motor settings")
    return replace(drive, **opts)


def run(args):
    design, trial = parse(args)
    drive = choose_motor(args)
    record = measure(
        args.dest,
        design,
        trial,
        both=not args.single,
        refine=args.refine,
        progress=not args.json,
        drive=drive,
    )
    if args.json:
        print(json.dumps(record, indent=2, allow_nan=False))
        return
    print("Load (pN nm)    Step (fs)  Work to load  Peak mesh (nN)  Min r/σ   Checks")
    for r in record["launches"]:
        check = "pass" if not r["violations"] else ", ".join(r["violations"])
        print(
            f"{r['trial']['load']:12.1f}    {r['dt_ps'] * 1000:9.4f}  {r['delivery']:12.2%}  {r['peak_nn']['mesh']:14.3f}  {r['r_over_sigma']:7.3f}   {check}"
        )
    if drive is not None:
        print("Load (pN nm)    Step (fs)    Input travel    Output travel     Peak torque (pN nm)")
        for r in record["launches"]:
            print(
                f"{r['trial']['load']:12.1f}    {r['dt_ps'] * 1000:9.4f}    {r['input_fraction']:12.2%}     {r['output_fraction']:12.2%}    {r['peak_input_pn_nm']:20.2f}"
            )
    for pair in record["paired"]:
        print(f"Paired service at {pair['dt_ps'] * 1000:g} fs   {pair['paired_service']:.2%}")
    print("Measurements and assembly saved to", args.dest)
