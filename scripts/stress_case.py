"""Repeat a speed trial from its original ID on chosen programs or exported S8–S16 pairs."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears import mount_game, operating, panel, speed, speed_search, tandem
from nanollm.gears.parts import Mesh


def run(args):
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    cfg, plan = [mount_game.read(Path(f"configs/{k}.json")) for k in ("speed", "speed-test")]
    case = operating.condition(cfg, plan, args.stage, args.case)
    if not (args.designs or args.pairs):
        raise ValueError("Supply --designs or --pairs")
    if len(set(args.designs)) != len(args.designs):
        raise ValueError("Repeated catalog entry")
    records = {}
    if args.designs:
        choices = mount_game.read(args.report)["choices"]
        if not set(args.designs) <= set(choices):
            raise ValueError(f"Designs available: {', '.join(choices)}")
        if args.stage != "confirm" and not set(args.designs) <= set(plan["subset"]):
            raise ValueError("These designs were not included in the smaller panel")
        arena = speed.FullArena(cfg)
        for name in args.designs:
            program = choices[name]
            if not speed_search.legal(program, arena.codes, cfg["limits"]):
                raise ValueError("Invalid speed program")
            a, b, *mount = program
            pair = Mesh(arena.a[a].part, arena.b[b].part)
            records[name] = (
                pair,
                tandem.Mount(*mount),
                dict(program=program, report=digest(args.report)),
            )
    for root in args.pairs:
        _, pair, mount, _ = panel.open_pair(root)
        label = "export-" + root.name
        if label in records:
            raise ValueError("Use distinct directory names for each pair")
        records[label] = (pair, mount, dict(pair_sha256=digest(root / "pair.json")))

    results = {}
    for name, (pair, mount, source) in records.items():
        metrics = operating.measure(pair, mount, cfg, plan, args.stage, args.case)
        outcome = operating.failure(metrics, cfg["duty"]["support"]) or "pass"
        results[name] = dict(outcome=outcome, source=source, measurements=metrics)
        ratio = metrics.get("delivery_fraction") if metrics["accurate"] else None
        print(
            name, outcome, "peak nN", metrics.get("peak_reaction_nn"), "delivery", ratio, flush=True
        )
    if args.output:
        atomic_json(
            args.output,
            dict(
                stage=args.stage,
                case=args.case,
                perturbation=case,
                mode=plan["protocol"][args.stage],
                duty=cfg["duty"],
                results=results,
            ),
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["confirm", "refine", "long"], default="confirm")
    p.add_argument("--case", type=int, required=True, help="Original one-based test number")
    p.add_argument("--designs", nargs="+", default=[], help="Names from reports/speed.json")
    p.add_argument(
        "--pairs", type=Path, nargs="+", default=[], help="Additional pair directories to test"
    )
    p.add_argument("--report", type=Path, default=Path("reports/speed.json"))
    p.add_argument("--output", type=Path, help="New JSON file for full measurements")
    run(p.parse_args())
