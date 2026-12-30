"""Design, compare and simulate gears and bearings using AtomPile."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from atompile.version import __version__

from . import commands as product
from .geometry import Bearing, Tube

DATA = Path("artifacts/atompile")
MODELS = Path("weights")
CACHE = Path(".local")


START = ("demo", "place", "turns", "joint", "bevel", "compose", "query")
MORE = {
    "Design a pair": "design cuts carve synthesize",
    "Revise a design": "repair rebuild steady optimize retrofit engineer revise",
    "Compare designs": "replay drives cycles match challenge view",
    "Run a drivetrain": "idler backdrive large torque radial duty commission",
    "Inspect motion": "pose hydrogen step measure stress",
    "Build data": "simulate build verify",
    "Bearing baselines": "bearing-control duel train-control evaluate-control",
    "Legacy MLX": "ask",
}


def parser():
    p = argparse.ArgumentParser(
        prog="nanollm",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Other commands\n"
        + "\n".join(f"  {group:<20}{names}" for group, names in MORE.items())
        + "\n\nUse nanollm COMMAND --help for options. For AtomPile use atompile --help."
        + "\nSee docs/INDEX.md for study guides and docs/training.md for 120B training.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = p.add_subparsers(required=True, dest="cmd", title="Start here", metavar="COMMAND")

    def command(name, help):
        details = {"help": help} if name in START else {}
        return commands.add_parser(name, description=help, **details)

    def data_cmd(name, help):
        c = command(name, help)
        c.add_argument("--data", type=Path, default=DATA)
        return c

    c = command(
        "demo", "Replay a 120B gear design and compare tooth cuts offline with a C compiler"
    )
    c.add_argument("dest", type=Path, help="A new output directory")
    c.add_argument(
        "--program",
        nargs=5,
        metavar=("DRIVER", "FOLLOWER", "SPAN", "AXIAL", "CLOCK"),
        help="Also test a design of your own, e.g. 001 102 204 303 404",
    )
    c.add_argument(
        "--challenge",
        action="store_true",
        help="Apply 15 conditions plus a time-step check per design",
    )
    c.add_argument(
        "--workers", type=int, default=2, help="Concurrent challenge trials from 1 to 12"
    )

    from . import example_replay, placement

    placement.configure(command)
    example_replay.configure(command)
    for name in dict.fromkeys((*START, *product.COMMANDS)):
        if name not in product.COMMANDS:
            continue
        product.configure(command(name, product.COMMANDS[name]), name)

    for name in ("bearing-control", "ask"):
        c = command(
            name,
            "Propose atom positions using the small bearing control"
            if name == "bearing-control"
            else "Parse a request with the legacy MLX adapter from an archived installation",
        )
        if name == "ask":
            c.add_argument("prompt")
            c.add_argument("--mlx-python", type=Path, default=Path("venv/bin/python"))
            c.add_argument("--adapter", type=Path, default=Path("artifacts/nanollm-mlx"))
        else:
            c.add_argument("--shaft", type=Tube.parse, required=True, help="e.g. A8x17 or Z14x11")
            c.add_argument("--load", type=float, required=True, help="Radial load in nN (1 to 8)")
            c.add_argument("--goal", choices=["smooth", "light"], default="smooth")
        c.add_argument("--model", type=Path, default=MODELS / "model.safetensors")
        c.add_argument("--top", type=int, default=1)
        c.add_argument(
            "--fresh", action="store_true", help="Only propose designs outside the catalog"
        )
        c.add_argument(
            "--verify", action="store_true", help="Run a full static LAMMPS scan on each proposal"
        )
        c.add_argument("--out", type=Path, help="Write design.json and XYZ files")
    c = command("measure", "Run a rigid scan on a single bearing and print its measurements")
    c.add_argument("id", type=Bearing.parse, help="e.g. A8x17_Z23x6_0.35")
    c.add_argument(
        "--out", type=Path, help="Optional .npz for raw [probe, angle, observable] traces"
    )
    c = command("simulate", "Generate or resume the LAMMPS scan cache")
    c.add_argument("--jobs", type=int, default=2)
    c.add_argument("--limit", type=int)
    c.add_argument("--split", choices=["train", "validation", "test"])
    c.add_argument("--cache", type=Path, default=CACHE / "scans")
    c = data_cmd("build", "Create an AtomPile configuration")
    c.add_argument("part", choices=["reference", "instructions", "classic", "bearings", "pinion"])
    c.add_argument("--cache", type=Path, default=CACHE)
    c.add_argument("--jobs", type=int, default=2)
    data_cmd("verify", "Check full bearing geometry, labels, IDs and dataset splits")
    c = data_cmd(
        "train-control", "Train the small bearing control and play against historical checkpoints"
    )
    c.add_argument("--out", type=Path, default=Path("runs/model"))
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--epochs", type=int, default=120)
    c.add_argument("--rounds", type=int, default=600)
    c = data_cmd(
        "evaluate-control", "Compare the small bearing control against baselines on held-out data"
    )
    c.add_argument("--models", type=Path, default=MODELS)
    c.add_argument("--split", choices=["validation", "test", "pinion"], default="validation")
    c.add_argument("--out", type=Path, required=True)
    c = data_cmd("duel", "Compare two legal designs on the same shaft")
    c.add_argument("first", type=Bearing.parse)
    c.add_argument("second", type=Bearing.parse)
    c.add_argument("--load", type=float, required=True)
    c.add_argument("--goal", choices=["smooth", "light"], default="smooth")
    c = data_cmd("stress", "Run 300 K loaded spin diagnostics for the held-out 4 nN designs")
    c.add_argument("--test-report", type=Path, default=Path("reports/test.json"))
    c.add_argument("--jobs", type=int, default=2)
    c.add_argument("--out", type=Path, default=Path("reports/stress.json"))
    return p


def design_command(args):
    from .design import design
    from .game import Brief
    from .prompts import decode_request

    if args.cmd == "ask":
        output = subprocess.check_output(
            [
                str(args.mlx_python),
                "scripts/assistant.py",
                "--adapter",
                str(args.adapter),
                "brief",
                "--",
                args.prompt,
            ],
            text=True,
            timeout=180,
        )
        params = decode_request(output)
        brief = Brief(Tube.parse(params["shaft"]), params["load_nn"], params["goal"])
    else:
        brief = Brief(args.shaft, args.load, args.goal)
    result = design(brief, args.model, args.top, args.out, verify=args.verify, fresh=args.fresh)
    print(json.dumps(result, indent=2, allow_nan=False))


def build(args):
    if args.part == "reference":
        from .reference import export_reference

        print("Assemblies", export_reference(args.cache / "raw/diamond.zip", args.data))
    elif args.part == "instructions":
        from .instructions import make_instructions

        make_instructions(args.data)
    elif args.part == "classic":
        from .case_study import case_study

        case_study(args.data, args.cache / "case")
    elif args.part == "pinion":
        from .pinion import pinion_set

        pinion_set(args.data, args.cache / "pinion", args.jobs)
    elif args.part == "bearings":
        from .dataset import export_bearings

        export_bearings(args.cache / "scans", args.data)


def run(args):
    from dataclasses import asdict

    if args.cmd == "place":
        from .placement import run as place

        place(args)
    elif args.cmd == "demo":
        from .demo import run as demo

        demo(args.dest, args.program, args.challenge, args.workers)
    elif args.cmd == "replay":
        from .example_replay import execute

        execute(args)
    elif args.cmd in product.COMMANDS:
        product.run(args)
    elif args.cmd in ("bearing-control", "ask"):
        design_command(args)
    elif args.cmd == "simulate":
        from .generate import generate

        generate(args.cache, args.jobs, args.split, args.limit)
    elif args.cmd == "measure":
        import numpy as np

        from .lammps import Simulator, scan
        from .mechanics import metrics

        data = scan(Simulator.local(), args.id)
        print(json.dumps(asdict(metrics(data)), indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.out, scan=data)
    elif args.cmd == "build":
        build(args)
    elif args.cmd == "verify":
        from .dataset import verify_bearings

        print("Verified bearings", verify_bearings(args.data))
    elif args.cmd == "train-control":
        from .training import train

        train(args.data, args.out, CACHE / "features", args.seed, args.epochs, args.rounds)
    elif args.cmd == "evaluate-control":
        if args.split == "pinion":
            from .pinion import evaluate_pinion

            args.out.parent.mkdir(parents=True, exist_ok=True)
            print(evaluate_pinion(args.data, args.models / "model.safetensors", args.out))
        else:
            from .evaluation import write_report

            write_report(args.data, args.models, args.split, args.out, CACHE / "features")
    elif args.cmd == "stress":
        from .stress import compare

        compare(args.test_report, args.data, CACHE / "spin", args.out, args.jobs)
    elif args.cmd == "duel":
        from .catalog import split_for
        from .dataset import load_results
        from .game import BearingDuel, Brief

        env = BearingDuel(load_results(args.data, split_for(args.first.shaft)))
        env.reset(Brief(args.first.shaft, args.load, args.goal))
        reward, pair = env.step(args.first, args.second)
        print(json.dumps({"reward": reward, "outcomes": [asdict(row) for row in pair]}, indent=2))


def main():
    p = parser()
    argv = sys.argv[1:]
    if argv and argv[0] == "design" and "--shaft" in argv:
        argv[0] = "bearing-control"
    if argv and argv[0] in ("train", "evaluate"):
        argv[0] += "-control"
        print(
            "Using the small bearing control. See docs/training.md for the language model.",
            file=sys.stderr,
        )
    args = p.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
