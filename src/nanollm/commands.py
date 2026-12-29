"""Model inference, paired comparisons and physical replay from files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile.fetch import atomic_json, digest

COMMANDS = {
    "hydrogen": "Compare two small H displacements in a finite carbon/hydrogen fragment",
    "step": "Propose one local displacement and export a new XYZ frame",
    "query": "Inspect the neighborhood of an atom in one nonperiodic XYZ file",
    "revise": "Revise a moving drive in response to the measured stresses",
    "design": "Propose and check a gear mount, moving drive or bearing",
    "cuts": "List the legal tooth edits, atom counts and new hydrogen caps",
    "idler": "Build and check a three-rotor S8-S16-S16 transmission",
    "backdrive": "Drive either shaft of an S8-S16 transmission and measure each track",
    "carve": "Build and simulate an S8-S16 gear pair using two surface-row masks",
    "engineer": "Select a mounting, use measured feedback and rework both rotors in eight trials",
    "retrofit": "Redesign the teeth at a fixed gear mount and qualify a complete cycle",
    "commission": "Read an S16-S32 motor, adjust the installation and test three nominal turns",
    "large": "Rebuild a tested S16-S32 design and simulate one or more follower rotations",
    "view": "Create an offline 3D player from one or more exported gear pairs",
    "compose": "Rank a trained library of whole assemblies and simulate the best design",
    "synthesize": "Modify the teeth of two gears and export the simulated assembly",
    "optimize": "Use simulated loads and mounting errors to revise both teeth and placement",
    "challenge": "Test an assembly under 15 operating conditions and repeat nominal at half step",
    "torque": "Drive two free shafts with a constant input torque",
    "radial": "Measure motion and heat with a passive radial spring on the output shaft",
    "duty": "Change the load on a turning pair once per driver revolution",
    "match": "Compare two complete programs under the same randomized disturbances",
    "cycles": "Pick from five GPT-OSS placements on 96 held-out drive requests",
    "turns": "Choose among all 75 mounting positions on 960 drive requests",
    "rebuild": "Test a draft on both drives and offer one replacement after a failure",
    "drives": "Test one S8–H16 assembly under both prescribed speed and steady torque",
    "pose": "Export the atoms and bonds at one saved step of a two-drive simulation",
    "steady": "Measure a mounting and optional edit under constant torque in both directions",
    "repair": "Run four launches, read the failure and make two consecutive six-field edits",
    "joint": "Choose edits and a mounting together, then test the installed S8-H16 drive",
    "bevel": "Rotate 10,092 atoms on crossed shafts and measure work in both directions",
}


def configure(parser, mode):
    p = parser
    p.set_defaults(cmd=mode)
    if mode == "query":
        from .posttrain.symmetry import CUTOFFS, TASKS

        p.add_argument("frame", type=Path, help="One plain XYZ frame in angstroms")
        p.add_argument("--center", type=int, required=True, help="Zero-based site index")
        p.add_argument("--task", choices=TASKS, required=True)
        p.add_argument(
            "--cutoff", type=float, choices=CUTOFFS, help="Shell radius in Å, default 1.95"
        )
        p.add_argument("--choices", nargs=4, help="Species menu, default H C N O")
        p.add_argument("--method", help="Method for the force question")
        model = p.add_mutually_exclusive_group()
        model.add_argument("--adapter", type=Path, help="Also predict with the placement adapter")
        model.add_argument(
            "--recorded",
            type=Path,
            help="Replay the native-site predictions for this exact XYZ and question",
        )
        p.add_argument(
            "--rotations",
            type=int,
            choices=(1, 24),
            default=1,
            help="Average predictions after rotating and undoing axis changes",
        )
        p.add_argument("--report", type=Path, help="Save a new JSON file")
    elif mode == "hydrogen":
        p.add_argument("frame", type=Path, help="Plain nonperiodic XYZ in angstroms, only C and H")
        p.add_argument("--center", type=int, required=True, help="Zero-based index of the mobile H")
        p.add_argument(
            "--relative-to",
            type=int,
            required=True,
            help="Zero-based index of a fixed reference atom",
        )
        p.add_argument(
            "--distance", type=float, default=0.01, help="Displacement in Å, default 0.01"
        )
        p.add_argument("--arm", choices=("angular", "pair", "small", "omit"), default="angular")
        p.add_argument("--weights", type=Path, default=Path("weights/hydrogen.json"))
        p.add_argument("--report", type=Path, help="Save a new JSON file")
    elif mode == "step":
        from .local_axes import ACTIONS, STEPS

        p.add_argument("frame", type=Path, help="Input XYZ file in angstroms")
        p.add_argument("output", type=Path, help="New output directory")
        p.add_argument("--center", type=int, required=True, help="Zero-based site index")
        p.add_argument("--distance", type=float, choices=STEPS, default=STEPS[0])
        p.add_argument("--method", default="PBE-D3(BJ)/def2-SVP")
        choice = p.add_mutually_exclusive_group(required=True)
        choice.add_argument("--adapter", type=Path, help="Local force adapter directory")
        choice.add_argument("--recorded", type=Path, help="An exact contact prediction archive")
        choice.add_argument("--choice", choices=ACTIONS, help="A/B are ±x, C/D ±y, E/F ±z")
    elif mode == "revise":
        from .revision.design import configure as configure_revisions

        configure_revisions(p)
    elif mode == "design":
        p.add_argument("task", choices=("gear", "drive", "bearing"))
        p.add_argument("spec", type=Path, help="JSON brief")
        p.add_argument("output", type=Path, help="New output directory")
        options = p.add_mutually_exclusive_group()
        options.add_argument("--adapter", type=Path, help="Selected PEFT designer")
        options.add_argument("--recorded", type=Path, help="Replay one exact observation on CPU")
        options.add_argument("--opening", help="One manual program, including leading zeros")
        p.add_argument("--editor", type=Path, help="Optional editor with a locked.json receipt")
        p.add_argument(
            "--budget", type=int, help="Simulator calls, default five for model-based search"
        )
        p.add_argument("--no-xyz", action="store_true")
    elif mode == "idler":
        p.add_argument("dest", type=Path, help="New folder for the XYZ, MOL, simulation and audit")
        group = p.add_mutually_exclusive_group(required=True)
        group.add_argument(
            "--program",
            type=int,
            nargs=9,
            metavar=("A", "B", "C", "X1", "Z1", "K1", "X2", "Z2", "K2"),
            help="Three cut IDs followed by spacing, axial and registration indices for each mesh",
        )
        group.add_argument("--policy", help="A selected arm or program label from the idler report")
        p.add_argument("--report", type=Path, default=Path("reports/idler.json"))
        p.add_argument(
            "--stage",
            choices=("test", "refine", "endurance"),
            help="Panel for --case, default test",
        )
        p.add_argument(
            "--case", type=int, help="Replay a zero-based matched test case including both offsets"
        )
        p.add_argument("--load", type=int, help="Signed output load in pN nm, default 900")
        p.add_argument("--pitch", type=float, help="Time per pitch in ps, default 50")
        p.add_argument("--start", type=int, help="Starting pitch from 0 to 15, default 0")
        p.add_argument(
            "--cold", action="store_true", default=None, help="Start both free rotors at rest"
        )
        p.add_argument("--dt", type=float, help="Maximum timestep in ps, default 0.005")
        p.add_argument("--pitches", type=int, help="Travel in teeth, default one full cycle")
    elif mode == "backdrive":
        p.add_argument("dest", type=Path, help="New directory for the simulated transmission")
        design = p.add_mutually_exclusive_group()
        design.add_argument(
            "--variant", choices=("single", "aligned", "staggered", "intact", "opposed")
        )
        design.add_argument(
            "--program", type=Path, help="File with a shaft program and flipped flag"
        )
        p.add_argument("--input", choices=("S16", "S8"), default="S16")
        p.add_argument(
            "--case",
            type=int,
            choices=range(32),
            metavar="0..31",
            help="Replay one matched installation",
        )
        p.add_argument("--mode", choices=("warm", "half", "rest"), default="warm")
        p.add_argument(
            "--load", type=float, help="Signed reference torque on the actual follower in pN nm"
        )
        p.add_argument("--pitch", type=float, help="Time per tooth in ps")
        p.add_argument("--start", type=float, help="Initial position in small-wheel pitches")
        p.add_argument("--pitches", type=int, help="Requested tooth pitches (default 16)")
        p.add_argument("--dt", type=float, help="Maximum integration step in ps (default 0.02)")
    elif mode == "large":
        p.add_argument("dest", type=Path, help="New directory for coordinates, bonds and motion")
        p.add_argument("--mount", choices=("compact", "wide"), default="compact")
        p.add_argument("--cuts", choices=("stock", "driver", "follower", "both"), default="both")
        p.add_argument("--load", type=int, default=900, help="Signed load in pN nm")
        p.add_argument(
            "--pitch",
            type=int,
            choices=(50, 80, 100, 125, 150),
            default=150,
            help="Time per driver pitch in ps",
        )
        p.add_argument("--cycles", type=int, choices=(1, 2, 3), default=1)
        p.add_argument("--dt", type=float, choices=(0.01, 0.02), default=0.02)
    elif mode == "carve":
        p.add_argument("dest", type=Path, help="New directory for the assembled gears")
        p.add_argument(
            "--rows",
            nargs=2,
            type=int,
            required=True,
            metavar=("S8_MASK", "S16_MASK"),
            help="Decimal masks from cuts --all-rows",
        )
        p.add_argument("--span", type=float, required=True, help="Shaft spacing in angstroms")
        p.add_argument("--axial", type=float, required=True, help="Axial shift in angstroms")
        p.add_argument("--clock", type=int, required=True, help="Registration in follower teeth")
        p.add_argument("--load", type=int, default=810, help="Signed load in pN nm, default 810")
        p.add_argument("--pitch", type=float, default=54, help="Time per pitch in ps, default 54")
        p.add_argument("--dt", type=float, default=0.005, help="Maximum step in ps, default 0.005")
    elif mode == "cuts":
        p.add_argument("part", choices=("S8", "S16", "H16"))
        p.add_argument(
            "--all-rows",
            action="store_true",
            help="Show the expanded masks for carve (S8–S16) or drives (S8–H16)",
        )
        p.add_argument("--report", type=Path, help="Save the detailed edit catalog as JSON")
    elif mode == "commission":
        from .transmission.commission_design import configure as configure_commission

        configure_commission(p)
    elif mode == "engineer":
        from .revision import pipeline

        return pipeline.configure(p)
    elif mode == "retrofit":
        p.add_argument("request", type=Path, help="Drive brief and existing mount in JSON")
        p.add_argument("dest", type=Path, help="New folder for the geometry, motion and tests")
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--adapter", type=Path, help="Folder containing assembly.json")
        source.add_argument("--recorded", type=Path, help="Replay one exact assembly observation")
        source.add_argument(
            "--cuts",
            type=int,
            nargs=2,
            metavar=("DRIVER", "FOLLOWER"),
            help="Test one edit pair, 0 0 for intact",
        )
        p.add_argument("--budget", type=int, help="Screen 1–8 model proposals, default 8")
        p.add_argument("--workers", type=int, default=2, help="Screening threads, 1–8")
    elif mode == "compose":
        p.add_argument("request", type=Path)
        p.add_argument("dest", type=Path)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "--adapter", type=Path, help="Folder containing library.json and the adapter"
        )
        source.add_argument(
            "--recorded", type=Path, help="Replay a library recording directory on CPU"
        )
        source.add_argument(
            "--neighbors",
            action="store_const",
            const="speed",
            help="Rank on CPU by eight neighbors with fixed-speed scores (6 or 10 nN)",
        )
        source.add_argument(
            "--motor-neighbors",
            action="store_const",
            dest="neighbors",
            const="motor",
            help="Rank on CPU by eight neighbors with steady-torque scores (6 or 10 nN)",
        )
        p.add_argument(
            "--record-to", type=Path, help="Save one prediction and the library for offline use"
        )
        p.add_argument(
            "--budget", type=int, default=1, help="Screen the top 1 to 16 complete programs"
        )
        motor = p.add_mutually_exclusive_group()
        motor.add_argument(
            "--motor",
            action="store_true",
            dest="motor",
            help="Use steady torque with a 100 N/m guide",
        )
        motor.add_argument(
            "--fixed-speed",
            action="store_false",
            dest="motor",
            help="Use prescribed input speed only",
        )
        p.set_defaults(motor=None)
        p.add_argument("--pitches", type=int)
        p.add_argument("--dt", type=float, default=0.01, help="Maximum integration step in ps")
    elif mode == "synthesize":
        p.add_argument("request", type=Path)
        p.add_argument("dest", type=Path)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--adapter", type=Path)
        source.add_argument("--recorded", type=Path, help="Replay one exact observation on CPU")
        source.add_argument(
            "--program", nargs=5, metavar=("DRIVER", "FOLLOWER", "SPAN", "AXIAL", "TOOTH")
        )
        p.add_argument("--budget", type=int, default=1)
        p.add_argument("--pitches", type=int)
        p.add_argument("--dt", type=float, default=0.01, help="Maximum integration step in ps")
        p.add_argument(
            "--adjust-edit-prior",
            action="store_true",
            help="Experimentally correct for how often the teacher tried uncut gears",
        )
    elif mode == "optimize":
        p.add_argument("request", type=Path, help="Operating window in JSON")
        p.add_argument("dest", type=Path, help="New folder for the search and selected assembly")
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--adapter", type=Path, help="Assembly adapter on the GPU host")
        source.add_argument(
            "--recorded", type=Path, help="Replay a prediction for this exact request"
        )
        source.add_argument(
            "--uniform", action="store_true", help="Start from uniform probabilities"
        )
        p.add_argument(
            "--rounds", type=int, default=4, help="Search batches of eight programs (1–10)"
        )
        p.add_argument("--seed", type=int, default=347, help="Seed for design proposals")
        p.add_argument("--workers", type=int, default=2, help="Simulation threads (1–16)")
        p.add_argument(
            "--full-cycle",
            action="store_true",
            help="Qualify finalists and the intact center over complete cycles before selecting",
        )
    elif mode == "view":
        p.add_argument("output", type=Path, help="New self-contained HTML file")
        p.add_argument("folders", type=Path, nargs="+")
        p.add_argument("--labels", nargs="+", help="One name for each design")
        p.add_argument(
            "--motor",
            action="store_true",
            help="Compare steady torque and prescribed speed from seated motor designs",
        )
    elif mode in ("duty", "torque", "radial"):
        p.add_argument("folder", type=Path, help="Exported pair containing pair.json")
        if mode in ("torque", "radial"):
            p.add_argument(
                "--load", type=float, help="Signed resisting torque in pN nm at target speed"
            )
            if mode == "torque":
                p.add_argument(
                    "--gain",
                    type=float,
                    default=1.0,
                    help="Multiply the ideal input torque by this factor",
                )
                p.add_argument(
                    "--stiffness", type=float, help="Let the output shaft slide on a spring in N/m"
                )
                p.add_argument(
                    "--zeta", type=float, help="Damping ratio with --stiffness, default 0.3"
                )
            else:
                support = p.add_mutually_exclusive_group()
                support.add_argument("--locked", action="store_true", help="Keep the shaft fixed")
                support.add_argument(
                    "--stiffness",
                    type=float,
                    default=100.0,
                    help="Spring constant in N/m, default 100",
                )
                p.add_argument(
                    "--zeta", type=float, default=0.3, help="Ratio to critical damping, default 0.3"
                )
            p.add_argument(
                "--pitches",
                type=int,
                help="Duration in nominal pitch times, default one meshing cycle",
            )
            p.add_argument("--cold", action="store_true", help="Start both rotors from rest")
        else:
            p.add_argument(
                "--loads",
                type=float,
                nargs="+",
                required=True,
                help="Signed torque in pN nm at target speed, one per driver turn",
            )
        p.add_argument("--pitch", type=float, help="Target picoseconds per tooth")
        p.add_argument("--support", type=float, help="Maximum reaction in nN")
        p.add_argument("--dt", type=float, default=0.005, help="Maximum step in ps")
        p.add_argument(
            "--start", type=int, default=0, help="Initial driver tooth, starting at zero"
        )
        p.add_argument("--span-error", type=float, default=0.0, help="Spacing error in Å")
        p.add_argument("--axial-error", type=float, default=0.0, help="Axial error in Å")
        p.add_argument("--scale", type=float, default=1.0, help="Contact distance multiplier")
        p.add_argument("--report", type=Path, help="Save full work and force summaries to JSON")
        p.add_argument("--trace", type=Path, help="Save all samples as a compressed NumPy archive")
    elif mode == "challenge":
        p.add_argument("folders", type=Path, nargs="+")
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--plan", type=Path, default=Path("configs/beam.json"))
    elif mode == "bevel":
        from .bevel import command

        command.configure(p)
    elif mode == "rebuild":
        from .workshop import rebuild_live

        rebuild_live.configure(p)
    elif mode == "drives":
        from .workshop import drive_replay

        drive_replay.configure(p)
    elif mode == "pose":
        from .workshop import drive_pose

        drive_pose.configure(p)
    elif mode == "steady":
        from .rival import steady

        steady.configure(p)
    elif mode == "repair":
        from .rival import command

        command.configure(p)
    elif mode == "joint":
        from .gears import joint_command

        joint_command.configure(p)
    elif mode == "turns":
        from .gears import turn_exam

        turn_exam.configure(p)
    elif mode == "cycles":
        from .gears import cycle_exam, cycle_models

        sub = p.add_subparsers(dest="operation", required=True)
        export = sub.add_parser("export", help="Write the 96 blind prompts and short measurements")
        export.add_argument("out", type=Path, help="New JSON Lines file")
        choose = sub.add_parser(
            "choose", help="Write one choice per request without opening scores"
        )
        choose.add_argument("out", type=Path, help="New JSON file")
        choose.add_argument(
            "--policy", choices=cycle_exam.POLICIES + tuple(cycle_models.POLICIES), required=True
        )
        score = sub.add_parser("score", help="Evaluate two submissions on the four full turns")
        score.add_argument("candidate", type=Path, help="Submitted choices JSON")
        score.add_argument("--against", type=Path, help="Opponent choices, default first proposal")
        score.add_argument(
            "--json", action="store_true", help="Show paired scores and gear pair breakdowns"
        )
    elif mode == "match":
        p.add_argument("request", type=Path)
        for name in ("left", "right"):
            p.add_argument("--" + name, nargs=5, required=True, metavar="CODE")
        p.add_argument(
            "--rounds", type=int, default=1, help="Reevaluate both programs with fresh disturbances"
        )
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--full-cycle", action="store_true")
        p.add_argument(
            "--motor",
            action="store_true",
            help="Use steady torque, a sliding guide and a cold reverse test",
        )
        p.add_argument(
            "--portable",
            action="store_true",
            help="Compile in a temporary directory and use both bundled rotor files",
        )
        p.add_argument("--report", type=Path)
    else:
        raise ValueError("Unknown design command")
    return p


def read(path):
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ValueError("Expected a single JSON object")
    return result


def query(args):
    from .sites import prepare, read_xyz

    if args.report and args.report.exists():
        raise FileExistsError("Choose a new site report")
    if not (args.adapter or args.recorded) and args.rotations != 1:
        raise ValueError("Rotation averaging requires --adapter or --recorded")
    item = prepare(
        *read_xyz(args.frame),
        args.center,
        args.task,
        cutoff=args.cutoff,
        choices=args.choices,
        method=args.method,
    )
    result = dict(frame_sha256=digest(args.frame), **item.describe())
    if args.adapter:
        from .posttrain.inference import Designer

        model = Designer.open(args.adapter)
        result["designer_sha256"] = digest(args.adapter / "designer.json")
        result["prediction"] = item.predict(model, ensemble=args.rotations == 24)
    elif args.recorded:
        from . import site_replay

        archive = site_replay.load(args.recorded)
        result.update(site_replay.lookup(archive, result["frame_sha256"], item, args.rotations))
        result["recorded_sha256"] = digest(args.recorded)
    if args.report:
        atomic_json(args.report, result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def hydrogen(args):
    import numpy as np

    from .hydrogen import Hydrogen
    from .sites import read_xyz

    if args.report and args.report.exists():
        raise FileExistsError("Choose a new hydrogen report")
    z, x = read_xyz(args.frame)
    i, j = args.center, args.relative_to
    if not 0 <= i < len(z) or z[i] != 1:
        raise ValueError("Choose a hydrogen center by its zero-based site index")
    if not 0 <= j < len(z) or i == j:
        raise ValueError("Choose a different reference site by its zero-based index")
    direction = x[i] - x[j]
    gap = float(np.linalg.norm(direction))
    if gap < 1e-10:
        raise ValueError("Center and reference overlap")
    direction /= gap
    if not np.isfinite(args.distance) or not 0 < args.distance < gap:
        raise ValueError("Choose a positive step smaller than the separation")
    try:
        model = Hydrogen.load(args.weights, args.arm)
        if np.shape(model.coefficients) != (len(model.coefficients),):
            raise ValueError("Expected one vector of coefficients")
        force = model.force(z, x, i)
        change = dict(stay=0.0)
        for move, sign in (("away", 1), ("toward", -1)):
            change[move] = model.change(z, x, i, sign * args.distance * direction)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid hydrogen model") from exc
    result = dict(
        frame_sha256=digest(args.frame),
        weights_sha256=digest(args.weights),
        model="atompile-hydrogen-v1",
        arm=args.arm,
        center=i,
        relative_to=j,
        separation_angstrom=gap,
        step_angstrom=args.distance,
        away_unit=direction.tolist(),
        force_ev_a=force.tolist(),
        projected_away_ev_a=float(force @ direction),
        delta_ev=change,
        choice=min(change, key=change.get),
    )
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.report:
        atomic_json(args.report, result)
    print(output)


def step(args):
    from .directions.move import run

    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def cuts(args):
    from nanollm.gears import carve, parts

    if args.report and args.report.exists():
        raise FileExistsError("Choose a new catalog report")
    if args.part in ("S8", "H16"):
        # S8 uses the same masks as in the earlier beam assembly. Both
        # drawings ship with the base wheel and need no local reference file.
        from .gears import joint

        rotor = joint.parts_bank()[joint.KEYS.index(args.part)][0].part
    elif args.all_rows:
        from .gears import beam

        rotor = beam.recover().mesh.follower
    else:
        rotor = parts.cad(args.part)
    if args.all_rows:
        from .gears import speed

        variants, mapping, _ = speed.catalog(rotor)
        reverse = {v: k for k, v in mapping.items()}
        rows = [
            dict(mask=i, original_edit=reverse.get(i), **item.manifest())
            for i, item in variants.items()
        ]
        print("Mask    Atoms   Removed C   New H   Rows removed on each tooth")
        for r in rows:
            print(
                f"{r['mask']:4d}    {r['atoms']:5d}   {r['deleted_carbons']:9d}   {r['hydrogen_caps']:5d}   {', '.join(r['recipe']) or 'intact'}"
            )
        if args.report:
            atomic_json(args.report, dict(part=args.part, bits=list(carve.TYPES), variants=rows))
        return
    variants, _ = carve.catalog(rotor)
    rows = []
    print("Driver  Follower   Atoms   Removed C   New H   Rows removed on each tooth")
    for code, variant in sorted(variants.items()):
        row = dict(driver=f"0{code:02d}", follower=f"1{code:02d}", **variant.manifest())
        rows.append(row)
        recipe = ", ".join(row["recipe"]) or "intact"
        print(
            f"{row['driver']}     {row['follower']}       {row['atoms']:5d}   "
            f"{row['deleted_carbons']:9d}   {row['hydrogen_caps']:5d}   {recipe}"
        )
    if args.report:
        atomic_json(args.report, dict(part=args.part, variants=rows))
        print(args.report)


def idler(args):
    from .transmission import dynamics, export

    if args.policy is not None:
        program, origin = export.select(args.report, args.policy)
    else:
        program, origin = args.program, None
    duty, controls, origin = export.operating_point(args, origin)
    result = export.build(dynamics.Domain(), args.dest, program, duty, origin=origin, **controls)
    print(args.dest / "transmission.json", sum(result["counts"]), "atoms")
    print(json.dumps(result["simulation"], indent=2, allow_nan=False))


def backdrive(args):
    from .gears import drive_export

    program, spec, flipped, source = drive_export.assignment(args)
    report = drive_export.build(args.dest, program, spec, flipped, **source)
    print(args.dest / "pair.json", report["composition"]["atoms"], "atoms")
    print(
        json.dumps(
            dict(simulation=report["simulation"], plane_loads=report["source"].get("plane_loads")),
            indent=2,
            allow_nan=False,
        )
    )


def large_pair(args):
    """Rebuild the nominal geometry from the large-pair study, without fitted weights."""
    from types import SimpleNamespace

    from .gears import exchange, large, retrofit

    if not 0 < abs(args.load) <= 2000:
        raise ValueError("Use a signed load between 1 and 2000 pN nm in magnitude")
    name = args.mount + "_" + args.cuts
    config = Path("configs/large.json")
    plan = read(config)
    program = large.arms(plan)[name]
    driver, follower = plan["pair"].split("-")
    duty = SimpleNamespace(
        load=args.load, pitch=args.pitch, goal="delivery", support=plan["duty"]["support"]
    )
    if args.dest.exists():
        raise FileExistsError("Choose a new assembly directory")
    data = exchange.package(
        args.dest,
        retrofit.variants(driver)[program[0]],
        retrofit.variants(follower)[program[1]],
        large.Mount(*program[2:]),
        duty,
        pitches=plan["pitches"] * args.cycles,
        dt=args.dt,
        provenance=dict(
            study=plan["version"], config_sha256=digest(config), program=program, variant=name
        ),
    )
    stats = data["simulation"]
    print(name, data["composition"]["atoms"], "atoms", args.dest / "pair.json")
    print(
        stats["status"],
        "admissible",
        stats["admissible"],
        "delivery",
        stats.get("delivery_fraction"),
    )


def carve_pair(args):
    from types import SimpleNamespace

    from .gears import exchange, panel, speed, speed_search, tandem

    if args.dest.exists():
        raise FileExistsError("Choose a new assembly directory")
    if (
        not 0 < abs(args.load) <= 2000
        or not 15 <= args.pitch <= 60
        or not 0 < args.dt <= 0.05
        or args.dt * 5_000_000 < 16 * args.pitch
    ):
        raise ValueError(
            "Require absolute load 1–2,000 pN nm, pitch time 15–60 ps, and up to 5,000,000 steps no larger than 0.05 ps"
        )
    cfg = read(Path("configs/speed.json"))
    program = [*args.rows, args.span, args.axial, args.clock]
    if not speed_search.legal(program, range(1024), cfg["limits"]):
        raise ValueError(
            "Use masks from cuts --all-rows, span 77.5–81.75 by 0.125 Å, axial −7–7 by 0.25 Å and clock 0–15"
        )
    arena = speed.FullArena(cfg)
    if not speed_search.legal(program, arena.codes, cfg["limits"]):
        raise ValueError("Rejected or redundant mask. See nanollm cuts S8 --all-rows")
    provenance = dict(
        program=program,
        encoding="surface-mask-v1",
        reference_sha256=cfg["source"],
        catalog_sha256=digest(Path(speed.__file__)),
    )
    duty = SimpleNamespace(**dict(cfg["duty"], load=args.load, pitch=args.pitch))
    exchange.package(
        args.dest,
        arena.a[args.rows[0]],
        arena.b[args.rows[1]],
        tandem.Mount(*program[2:]),
        duty,
        dt=args.dt,
        provenance=provenance,
    )
    report = panel.open_pair(args.dest)[0]
    print(
        json.dumps(
            dict(
                source=provenance,
                composition=report["composition"],
                simulation=report["simulation"],
            ),
            indent=2,
            allow_nan=False,
        )
    )


def place(args):
    from nanollm.replay import Recorded
    from nanollm.search.design import as_example, save_result, solve

    if args.output.exists():
        raise FileExistsError("Choose an unused design directory")
    if not (args.editor or args.adapter or args.recorded or args.opening):
        raise ValueError("Supply --adapter, --recorded, --editor or a manual --opening")
    data = read(args.spec)
    try:
        example = as_example(args.task, data.get("brief", data))
    except TypeError as err:
        raise ValueError("Malformed design brief") from err
    budget = args.budget
    if budget is None:
        budget = 5 if args.editor or args.adapter or args.recorded else 1
    if not 1 <= budget <= min(len(example.actions), 5):
        raise ValueError("Use a budget from one through five")
    editor = lm = None
    if args.editor:
        from nanollm.search.trial import restore

        editor = restore(args.editor)
    if args.adapter:
        from nanollm.posttrain.inference import Designer

        lm = Designer.open(args.adapter)
    source = {
        "language": digest(args.adapter / "designer.json") if lm else None,
        "editor": digest(args.editor / "locked.json") if editor else None,
        "manual": args.opening,
    }
    if args.recorded:
        lm = Recorded.open(args.recorded, args.task, data.get("brief", data))
        source.update(language=lm.data["adapter_sha256"], recorded=digest(args.recorded))
    state, predictions = solve(example, budget, language=lm, editor=editor, opening=args.opening)
    result = save_result(args.output, state, example, predictions, source, xyz=not args.no_xyz)
    for t in result["attempts"]:
        print(t["code"], f"utility {t['utility']:.5f}", "passes" if t["admissible"] else "fails")
    print("Selected", result["best"], "all constraints satisfied", result["all_conditions_pass"])
    print(args.output / "design.json")


def retrofit(args):
    from .gears import installed

    print(json.dumps(installed.run(args), indent=2, allow_nan=False))


def compose(args):
    spec = read(args.request)
    settings = dict(budget=args.budget, pitches=args.pitches, dt=args.dt, motor=args.motor)
    if args.neighbors:
        from .library.lookup import portable

        if args.record_to is not None:
            raise ValueError("--record-to needs a live adapter")
        data = portable(spec, args.dest, powered=args.neighbors == "motor", **settings)
        print("Prescribed-speed replay", args.dest / "prescribed.html")
    else:
        from .library.design import compose as rank_designs

        data = rank_designs(
            spec,
            args.dest,
            adapter=args.adapter,
            recorded=args.recorded,
            record_to=args.record_to,
            **settings,
        )
    if "motor" in data:
        sim = data["motor"]
        print(*data["source"]["codes"], data["composition"]["atoms"], "atoms")
        print(
            "Steady torque",
            sim["status"],
            "admissible",
            sim["admissible"],
            "delivery",
            sim.get("delivery_fraction"),
            "work credit",
            sim["credit"],
        )
        if sim["failures"]:
            print("Failed", ", ".join(sim["failures"]))
        print(args.dest / "motor.json")
        print(
            "Prescribed-speed control",
            data["simulation"]["status"],
            "admissible",
            data["simulation"]["admissible"],
            args.dest / "pair.json",
        )
        return
    print_assembly(data, args.dest)


def synthesize(args):
    from nanollm.synthesis.design import design

    data = design(
        read(args.request),
        args.dest,
        adapter=args.adapter,
        recorded=args.recorded,
        manual=args.program,
        adjust_edit_prior=args.adjust_edit_prior,
        budget=args.budget,
        pitches=args.pitches,
        dt=args.dt,
    )
    print_assembly(data, args.dest)


def optimize(args):
    from .optimize import solve

    report = solve(
        read(args.request),
        args.dest,
        adapter=args.adapter,
        recorded=args.recorded,
        uniform=args.uniform,
        rounds=args.rounds,
        seed=args.seed,
        workers=args.workers,
        full_cycle=args.full_cycle,
    )
    print(report["source"]["trials"], "search trials, selected full-cycle result below")
    print_assembly(report, args.dest)


def print_assembly(data, dest):
    print(*data["source"]["codes"], data["composition"]["atoms"], "atoms")
    sim = data["simulation"]
    print(sim["status"], "admissible", sim["admissible"], "delivery", sim.get("delivery_fraction"))
    print(dest / "pair.json")


def duty(args):
    import numpy as np

    from .gears import duty as load_steps
    from .gears.panel import open_pair

    files = [v.resolve() for v in (args.report, args.trace) if v is not None]
    if len(set(files)) != len(files) or any(p.exists() for p in files):
        raise ValueError("Use different new files for the trace and report")
    _, pair, mount, original = open_pair(args.folder)
    single = args.cmd in ("torque", "radial")
    program = load_steps.Duty(
        (original.load if args.load is None else args.load,) if single else tuple(args.loads),
        original.pitch if args.pitch is None else args.pitch,
        args.dt,
        original.support if args.support is None else args.support,
        args.start,
        args.span_error,
        args.axial_error,
        args.scale,
    )
    if args.cmd == "radial":
        from .transmission import radial

        summary, trace = radial.run(
            pair,
            mount,
            program,
            stiffness=None if args.locked else args.stiffness,
            zeta=args.zeta,
            pitches=args.pitches,
            cold=args.cold,
            record=args.trace is not None,
        )
        columns = radial.COLUMNS
    elif args.cmd == "torque":
        from .transmission import coupled, torque

        if args.stiffness is None and args.zeta is not None:
            raise ValueError("Use --stiffness to enable the radial damper")
        engine = torque if args.stiffness is None else coupled
        support = (
            {}
            if engine is torque
            else dict(stiffness=args.stiffness, zeta=0.3 if args.zeta is None else args.zeta)
        )
        summary, trace = engine.run(
            pair,
            mount,
            program,
            pitches=args.pitches,
            cold=args.cold,
            gain=args.gain,
            record=args.trace is not None,
            **support,
        )
        columns = engine.COLUMNS
    else:
        summary, trace = load_steps.run(pair, mount, program, record=args.trace is not None)
        columns = load_steps.COLUMNS
    summary["pair_sha256"] = digest(args.folder / "pair.json")
    if args.trace and trace is not None:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        with args.trace.open("xb") as file:
            np.savez_compressed(file, trace=trace, columns=np.array(columns))
        summary["trace_sha256"] = digest(args.trace)
    if args.report:
        atomic_json(args.report, summary)
    if single:
        print(json.dumps(summary, allow_nan=False, indent=2))
        return
    for i, trial in enumerate(summary["blocks"], 1):
        print(
            f"Turn {i} · {trial['load_pn_nm']:+g} pN nm · {trial['status']} · "
            f"peak {trial['peak_reaction_nn']:.5g} nN · passed {trial['admissible']}"
        )
    if summary["status"] == "unseated":
        print("Unseated", summary["reason"])
    print(
        "Passed",
        summary["admissible"],
        "delivery with failures at zero",
        round(summary["credit"], 6),
    )
    return summary


def challenge(args):
    from nanollm.gears.panel import challenge as measure

    plan = read(args.plan)
    for root in args.folders:
        print(root, measure(root, plan, args.workers)["primary"], flush=True)


def view(args):
    if args.motor:
        from nanollm.library.motor_view import export
    else:
        from nanollm.gears.pair_view import export

    rows = export(args.folders, args.output, args.labels)
    print(args.output, len(rows), "designs")


def bevel(args):
    from .bevel import command

    command.run(args)


def rebuild(args):
    from .workshop import rebuild_live

    rebuild_live.run(args)


def drives(args):
    from .workshop import drive_replay

    drive_replay.run(args)


def pose(args):
    from .workshop import drive_pose

    drive_pose.run(args)


def steady(args):
    from .rival import steady as motor

    motor.run(args)


def repair(args):
    from .rival import command

    command.run(args)


def joint(args):
    from .gears import joint_command

    joint_command.run(args)


def turns(args):
    from .gears import turn_exam

    turn_exam.run(args)


def cycles(args):
    from .gears import cycle_exam, cycle_models

    if args.operation == "export":
        cycle_exam.export(args.out)
        print("96 requests, 480 placements written to", args.out)
    elif args.operation == "score":
        from .gears import cycle_report

        result = cycle_models.score(args.candidate, args.against)
        print(
            json.dumps(result, allow_nan=False, indent=2)
            if args.json
            else cycle_report.table(result)
        )
    else:
        answers = cycle_models.submit(args.policy)
        cycle_exam.save(answers, args.out)
        print(len(answers), "choices written to", args.out)


def match(args):
    from contextlib import nullcontext

    from nanollm.synthesis.environment import AssemblyDuel
    from nanollm.synthesis.portable import PortableDuel

    if args.report and args.report.exists():
        raise FileExistsError("Choose a new match report")
    options = dict(
        rounds=args.rounds, workers=args.workers, full_cycle=args.full_cycle, powered=args.motor
    )
    with PortableDuel(**options) if args.portable else nullcontext(AssemblyDuel(**options)) as game:
        _play_match(args, game)


def _play_match(args, game):
    game.reset(read(args.request), seed=args.seed)
    total = 0.0
    for i in range(args.rounds):
        views, (left, _), _ = game.step(args.left, args.right)
        a, b = (v.history[-1] for v in views)
        total += left
        print(
            f"Round {i + 1}   left {a.utility:+.5f}   right {b.utility:+.5f}   payoff {left:+.5f}",
            flush=True,
        )
    print(f"Mean left payoff {total / args.rounds:+.5f}")
    if args.report:
        atomic_json(args.report, game.audit())
        print(args.report)


def run(args):
    if args.cmd == "commission":
        from .transmission.commission_design import run as run_commission

        return run_commission(args)
    if args.cmd == "engineer":
        from .revision import pipeline

        return pipeline.run(args)
    if args.cmd == "revise":
        from .revision.design import run as run_revision

        return run_revision(args)
    return {
        "query": query,
        "hydrogen": hydrogen,
        "step": step,
        "design": place,
        "cuts": cuts,
        "idler": idler,
        "backdrive": backdrive,
        "carve": carve_pair,
        "large": large_pair,
        "retrofit": retrofit,
        "view": view,
        "compose": compose,
        "synthesize": synthesize,
        "optimize": optimize,
        "challenge": challenge,
        "duty": duty,
        "torque": duty,
        "radial": duty,
        "match": match,
        "cycles": cycles,
        "turns": turns,
        "repair": repair,
        "drives": drives,
        "rebuild": rebuild,
        "pose": pose,
        "steady": steady,
        "joint": joint,
        "bevel": bevel,
    }[args.cmd](args)


def script(mode):
    parser = argparse.ArgumentParser(description=COMMANDS[mode])
    args = configure(parser, mode).parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
