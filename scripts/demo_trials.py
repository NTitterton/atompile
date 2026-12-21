"""Repeat every design and condition in an offline demonstration at 10, 5 and 2.5 fs."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.demo import CONDITIONS, FILES
from nanollm.gears import pair_view, panel, tandem, transfer
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.tournament import fingerprint

INTERVALS = (0.01, 0.005, 0.0025)


def recover(folder):
    plan = folder / "conditions.json"
    if digest(plan) != FILES[CONDITIONS]:
        raise ValueError("Use the challenge panel bundled with nanollm demo")
    data = json.loads(plan.read_bytes())
    example = json.loads((folder / "summary.json").read_bytes())
    if set(example["comparison"]) not in ({"greedy", "adjusted"}, {"greedy", "adjusted", "custom"}):
        raise ValueError("Unexpected example assemblies")
    subjects = {}
    for name, selection in example["comparison"].items():
        root = folder / name
        report, pair, mount, duty = panel.open_pair(root)
        cases = panel.conditions(data, duty)
        previous = json.loads((root / "panel/results.json").read_bytes())["trials"]
        if (
            selection["pair_sha256"] != digest(root / "pair.json")
            or selection["codes"] != report["source"]["codes"]
            or not pair_view.panel_summary(root, report)
            or cases != json.loads((root / "panel/recipe.json").read_bytes())["inputs"]
            or len(cases) != 16
            or cases.pop("half_step") != {"dt_ps": 0.005}
            or any("dt_ps" in case for case in cases.values())
        ):
            raise ValueError("Different programs or stresses")
        subjects[name] = (pair, mount, duty, cases, previous)
    return example, subjects


def check_trial(pair, mount, duty, case, step, trial):
    move = [0, 0, mount.span, mount.axial, mount.clock]
    verify_trial(
        trial,
        move,
        dict(start=0, **case),
        dict(pitches=math.lcm(pair.driver.teeth, pair.follower.teeth), dt=step),
        vars(duty),
        follower_teeth=pair.follower.teeth,
    )


def audit(folder, dest, workers, verify=False):
    demo, subjects = recover(folder)
    if not 1 <= workers <= 12:
        raise ValueError("Use 1 through 12 workers")
    manifest = dict(
        version="demo-steps-v1",
        script=digest(Path(__file__)),
        original=digest(folder / "summary.json"),
        original_physics=demo["physics"],
        compiled=transfer.compiled(),
        source=transfer.source_hashes(),
        proposals={k: v["codes"] for k, v in demo["comparison"].items()},
        files={k: json.loads((folder / k / "pair.json").read_bytes())["files"] for k in subjects},
        trials={k: v[3] for k, v in subjects.items()},
        intervals_ps=INTERVALS,
    )
    seed = fingerprint(manifest)
    schedule = [
        (k, key, dt)
        for dt in INTERVALS
        for k, (_, _, _, cases, _) in subjects.items()
        for key in cases
    ]

    def run(args):
        k, key, dt = args
        pair, mount, duty, cases, old = subjects[k]
        file = dest / "runs" / f"{k}-{key}-{int(1e6 * dt)}.json"
        case = cases[key]
        if not file.is_file() and not verify:
            n = math.lcm(pair.driver.teeth, pair.follower.teeth)
            row = tandem.evaluate(pair, mount, duty, case, pitches=n, dt=dt)
            check_trial(pair, mount, duty, case, dt, row)
            atomic_json(file, dict(study=seed, job=args, measurement=row, sha256=fingerprint(row)))
        info = json.loads(file.read_bytes())
        row = info["measurement"]
        if info["study"] != seed or info["job"] != list(args) or info["sha256"] != fingerprint(row):
            raise ValueError("Changed trial")
        check_trial(pair, mount, duty, case, dt, row)
        reference = (
            old[key]
            if dt == INTERVALS[0]
            else old["half_step"]
            if key == "nominal" and dt == INTERVALS[1]
            else None
        )
        return dict(
            design=k,
            case=key,
            dt_ps=dt,
            trial=row,
            matches=None if reference is None else row == reference,
        )

    with ThreadPoolExecutor(workers) as pool:
        rows = []
        for i, rec in enumerate(pool.map(run, schedule), 1):
            rows.append(rec)
            if i % 15 == 0:
                print(i, "of", len(schedule), rec["design"], rec["dt_ps"], flush=True)
    out = dest / "trials.json"
    result = dict(study=manifest, results=rows)
    if not verify and not out.exists():
        atomic_json(out, result)
    if fingerprint(json.loads(out.read_bytes())) != fingerprint(result):
        raise ValueError("Different integration results")
    print(digest(out), sum(r["matches"] is False for r in rows), "differences from original")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    audit(args.folder, args.dest, args.workers, args.verify)
