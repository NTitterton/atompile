"""Search for a mounting that transmits from either input. These are development cases."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears import backdrive as b
from nanollm.gears import opposed
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.tournament import fingerprint


def designs():
    spans = [79.0, 80.0, 81.0, 82.0, 78.0, 80.5, 79.5, 78.5]
    axial = [3, 5, 1, 6, -3, -5, -1, -6, 0, 4, -4, 2, -2]
    return {i: b.Program(53, 59, x, h, 0, 0.5) for i, (h, x) in enumerate(product(axial, spans))}


def trial(root, case, program, spec, *, verify, engine):
    path = root / f"{case:04}.json"
    if not path.exists() and not verify:
        atomic_json(
            path,
            dict(program=asdict(program), trial=asdict(spec), metrics=engine.run(program, spec)),
        )
    row = json.loads(path.read_text())
    if row["program"] != asdict(program) or row["trial"] != asdict(spec):
        raise ValueError(f"Different program or condition in {path}")
    direction = -1 if spec.input == "S16" else 1
    m = row["metrics"]
    verify_trial(
        m,
        [0, 0, program.span + spec.ds, direction * (program.axial + spec.dz), 0],
        dict(start=0, scale=spec.scale, cold=spec.cold),
        dict(pitches=spec.pitches, dt=spec.dt),
        dict(pitch=spec.pitch, load=spec.load, support=spec.support, goal="delivery"),
        follower_teeth=8 if direction < 0 else 16,
    )
    if not verify and spec.pitches == 16:
        print(
            root.name,
            case,
            m["status"],
            m["admissible"],
            m.get("peak_reaction_nn"),
            m.get("delivery_fraction"),
            flush=True,
        )
    return row


def summarize(rows):
    return dict(
        tested=len(rows),
        admissible=sum(m["metrics"]["admissible"] for m in rows),
        steps=sum(m["metrics"]["steps"] for m in rows),
        statuses=dict(Counter(m["metrics"]["status"] for m in rows)),
    )


def rank(results):
    passing = [m["delivery_fraction"] for m in results if m["admissible"]]
    return [len(passing), min(passing, default=0), sum(passing)]


def run(root, workers, verify, *, flip=False):
    methods = Path(b.__file__).parent
    plan = dict(
        search="bidirectional-screen-v1",
        cad=digest(b.parts.REFERENCE),
        methods={
            name: digest(methods / name)
            for name in [
                "backdrive.py",
                "retrofit.py",
                "carve.py",
                "tandem.py",
                "beam.py",
                "parts.py",
                "dynamics.py",
                "kinetic.py",
                "contact.c",
                "trajectory.c",
            ]
        },
    )
    if flip:
        plan["search"] = "opposed-screen-v1"
        plan["methods"]["opposed.py"] = digest(Path(opposed.__file__))
    engine = opposed if flip else b
    record = root / "protocol.json"
    if not verify and not record.exists():
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(record, plan)
    if json.loads(record.read_text()) != plan:
        raise ValueError("Changed simulator")
    p = designs()
    slow = b.Trial("S16", -450, 50)
    other = replace(slow, load=450)
    cases = {
        "axes": replace(slow, pitches=3),
        "cycle": slow,
        "opposite": other,
        "fast": slow.swap(),
        "fast_opposite": other.swap(),
    }
    keep = list(p)
    scores = {i: [] for i in p}
    summary = {}
    raw = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stage, spec in cases.items():
            folder = root / stage
            if not verify:
                folder.mkdir(parents=True, exist_ok=True)
            rows = list(
                pool.map(
                    lambda i, f=folder, s=spec: trial(f, i, p[i], s, verify=verify, engine=engine),
                    keep,
                )
            )
            raw[stage] = rows
            summary[stage] = {**summarize(rows), "spec": asdict(spec)}
            print(stage, summary[stage], flush=True)
            if stage != "axes":
                for i, row in zip(keep, rows, strict=True):
                    scores[i].append(row["metrics"])
            if stage in ["axes", "cycle"]:
                keep = [i for i, m in zip(keep, rows, strict=True) if m["metrics"]["admissible"]]
    leaders = sorted(keep, key=lambda i: rank(scores[i]), reverse=True)
    table = [
        dict(case=i, program=asdict(p[i]), score=rank(scores[i]), metrics=scores[i])
        for i in leaders
    ]
    return dict(
        protocol=plan,
        summary=summary,
        observations=fingerprint(raw),
        leaders=table,
        selected=table[0]["program"] if table else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--opposed",
        action="store_true",
        help="Turn the second track over about the line of centers",
    )
    args = parser.parse_args()
    key = "opposed" if args.opposed else "backdrive"
    args.report = args.report or Path(f"reports/{key}-screen.json")
    result = run(args.root or Path("runs") / key, args.workers, args.verify, flip=args.opposed)
    if args.verify:
        if json.loads(args.report.read_text()) != result:
            raise ValueError("Changed search results")
    else:
        atomic_json(args.report, result)
    print("Selected", result["selected"])


if __name__ == "__main__":
    main()
