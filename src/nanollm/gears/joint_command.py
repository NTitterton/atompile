"""Command-line preview and direct simulator for the S8-H16 design policy."""

from __future__ import annotations

import json
from pathlib import Path

from . import joint_agent as agent
from . import joint_live as live


def configure(parser):
    sub = parser.add_subparsers(dest="operation", required=True)
    fetch = sub.add_parser(
        "fetch", help="Get and verify the two policies and motion table for offline use"
    )
    fetch.add_argument(
        "--table-only", action="store_true", help="Skip the policy files when using --weights"
    )
    fetch.add_argument(
        "--verify", action="store_true", help="Check installed files without network access"
    )
    for operation, summary in (
        ("choose", "Propose one cut pair and an installation without simulation"),
        ("simulate", "Commit both choices and directly simulate all four conditions"),
    ):
        p = sub.add_parser(operation, help=summary)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--index", type=int, help="Request number within S8-H16, from 1 to 320")
        source.add_argument(
            "--state", type=Path, help="One checked GPT-OSS observation in safetensors format"
        )
        p.add_argument("--library", choices=("suggested", "matched"), default="suggested")
        p.add_argument("--policy", choices=agent.POLICIES, default="league")
        p.add_argument(
            "--seed",
            type=int,
            choices=agent.jp.SEEDS,
            help="One trained member, default averages all three",
        )
        p.add_argument("--weights", type=Path, help="Folder with the released joint policy files")
        p.add_argument("--json", action="store_true", help="Print the full machine-readable report")
        if operation == "simulate":
            p.add_argument(
                "out", type=Path, help="New folder for decisions, measurements and loaded poses"
            )
            opponent = p.add_mutually_exclusive_group()
            opponent.add_argument("--against", choices=agent.POLICIES, default="intact")
            opponent.add_argument(
                "--manual",
                nargs=2,
                metavar=("PROGRAM", "XYZ"),
                help="Compare with a program 0 to 14 at one XYZ code",
            )
            p.add_argument(
                "--draw",
                type=int,
                help="Choose an independent installation number, default uses the study's errors",
            )
            p.add_argument("--workers", type=int, default=2, choices=range(1, 5))
            p.add_argument("--refine", action="store_true", help="Also integrate at 2.5 fs")
        else:
            p.add_argument("--out", type=Path, help="Save all decisions to a new JSON file")


def show(doc, policy):
    r = agent.selection(doc, policy)
    print(f"S8–H16 · {doc['library']} menu · {policy}")
    print(
        f"Program {r['program']} · driver cut {r['driver']['cut']} · follower cut {r['follower']['cut']} · {r['atoms']:,} atoms"
    )
    print(
        f"Code {r['code']} · {r['span_angstrom']:.2f} Å spacing · {r['axial_angstrom']:+.2f} Å axial shift · tooth index {r['clock']}"
    )
    print(
        f"Estimated score {r['estimated_score']:.2%} · estimated passes {r['estimated_passes']}/4"
    )
    print("Use simulate to measure the result under installation error.")


def run(args):
    if args.operation == "fetch":
        from . import joint_assets

        files = joint_assets.obtain(agent.jm.ROOT, verify=args.verify, table_only=args.table_only)
        for key, path in files.items():
            print(f"Verified {joint_assets.FILES[key][0]:,} bytes · {path}")
        return
    model = agent.Agent.open(library=args.library, weights=args.weights)
    book = model.decisions(index=args.index, state=args.state, seed=args.seed)
    if args.operation == "choose":
        doc = dict(book, policy=args.policy, choice=agent.selection(book, args.policy))
        if args.out:
            with args.out.open("x", encoding="utf-8") as fp:
                json.dump(doc, fp, allow_nan=False, indent=2)
                fp.write("\n")
        if args.json:
            print(json.dumps(doc, allow_nan=False))
        else:
            show(doc, args.policy)
        return
    manual = (int(args.manual[0]), args.manual[1]) if args.manual else None
    result = live.simulate(
        args.out,
        book,
        policy=args.policy,
        against=args.against,
        manual=manual,
        draw=args.draw,
        workers=args.workers,
        refine=args.refine,
    )
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print(f"Measured {result['trajectories']} launches for one installation")
    for p in result["entrants"]:
        tag = live.locate(p["program"], p["code"])
        measures = result["machines"][tag]["measurements"]
        for m in measures:
            print(
                f"{p['role']} · program {p['program']} at {p['code']} · {1000 * m['dt_ps']:g} fs · {m['passed']}/4 passes · score {m['utility']:.2%} · mean credit {m['delivery']:.2%}"
            )
    print(args.out / "measurements.json")
