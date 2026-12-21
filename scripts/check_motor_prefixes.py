"""Replay the two-cycle budget panel and count first-cycle passes that later fail."""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.library import motor_budget as study
from nanollm.library import motor_budget_report, powered
from nanollm.synthesis import space
from nanollm.transmission import coupled

NAMES = ("league1", "league4", "lookup1", "lookup4")
ROOT = Path("runs/motor-prefixes")
REPORT = Path("reports/motor-prefixes.json")


def prefix(record, trace, pitches):
    """Rescore a prefix with its own expected work and second-half speed interval."""
    total = record["pitches"]
    target, remainder = divmod(record["requested_steps"] * pitches, total)
    if not 0 < pitches < total or remainder or target % 2:
        raise ValueError("Need a shorter interval with an even number of steps")
    cfg = dict(
        record,
        pitches=pitches,
        requested_steps=target,
        ideal_work_ev=record["ideal_work_ev"] * pitches / total,
    )
    if record["status"] == "unseated":
        if trace is not None or record["steps"]:
            raise ValueError("Unexpected unseated trace")
        return cfg
    if trace is None or len(trace) != record["steps"] + 1:
        raise ValueError("Missing trace")
    cfg.update(coupled.metrics(trace[: target + 1], cfg))
    return cfg


def compare(short, independent):
    if any(
        short[k] != independent[k]
        for k in ("failures", "status", "steps", "requested_steps", "pitches", "dt_ps")
    ):
        raise ValueError("Different result with an independent duration")
    for key in (
        "load_work_ev",
        "ideal_work_ev",
        "credit",
        "delivery_fraction",
        "late_throughput",
        "peak_reaction_nn",
    ):
        a, b = short.get(key), independent.get(key)
        if a is None or b is None:
            if a != b:
                raise ValueError("Incompatible missing measurements")
        elif not math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError(f"Different independent measurement for {key}")


def replay(p, row, index, job, reference, domain, control):
    req = space.Request.read(row["request"])
    mesh, mount = domain.build(req.window, row["programs"][index])
    kept = []
    for case, expected in zip(job["conditions"], reference, strict=True):
        result, trace = coupled.run(
            mesh,
            mount,
            powered.motor(req, case, job["dt"]),
            cold=case.get("cold", False),
            pitches=job["pitches"],
            stiffness=p["stiffness_n_m"],
            zeta=p["damping_ratio"],
            record=True,
        )
        if fingerprint(result) != fingerprint(expected):
            raise ValueError("Two-cycle replay changed")
        partial = []
        for length in (4, job["pitches"] // 2):
            shorter = prefix(result, trace, length)
            if control:
                independent = powered.measure(mesh, mount, req, case, dict(job, pitches=length), p)
                compare(shorter, independent)
            partial.append(shorter)
        kept.append(partial)
    return kept


def transitions(trials):
    """Rows hold failure lists at four pitches, one nominal cycle and two."""
    counts = Counter()
    late = Counter()
    recovery = Counter()
    for early, mid, end in trials:
        counts.update(
            four=int(not early),
            one=int(not mid),
            two=int(not end),
            late=int(not mid and bool(end)),
            recovered=int(bool(mid) and not end),
            lost_after_four=int(not early and bool(end)),
        )
        if not mid:
            late.update(end)
        if not end:
            recovery.update(mid)
    return dict(n=len(trials), **counts, late_reasons=dict(late), recovered_reasons=dict(recovery))


def summarize(choices, panels, group, conditions):
    out = {}
    for method in NAMES:
        values = [panels[i][choices[i]["actions"][method]] for i in group]
        out[method] = dict(
            total=transitions([v for tests in values for v in tests]),
            duties={c: transitions([q[j] for q in values]) for j, c in enumerate(conditions)},
        )
    return out


def measure(workers):
    data = study.collect("check")
    primary = study.read(study.REPORT)
    if not motor_budget_report.same(primary, motor_budget_report.summarize(data)):
        raise ValueError("Budget report does not match the sealed programs")
    p = data["plan"]
    if workers and study.environment() != study.read(study.ROOT / "recipe.json")["environment"]:
        raise ValueError("Replay on the same kernel build as the original motor panel")
    domain = space.Domain() if workers else None
    sizes = study.motor_score.dimensions()
    stamp = dict(script=digest(Path(__file__)), budget=digest(study.REPORT), choices=data["seal"])
    if workers:
        save(ROOT / "recipe.json", stamp)
    if study.read(ROOT / "recipe.json") != stamp:
        raise ValueError("Prefix inputs changed")

    def one(row):
        i = row["index"]
        choices = data["choices"][i]["actions"]
        ids, job = study.scheduled(p, row, "test", choices)
        base = data["panels"]["test"][i]
        path = ROOT / f"{i:03d}.json"
        template = dict(inputs=stamp, request=i, ids=ids, original=fingerprint(base))
        controls = 0
        if workers and not path.exists():
            rows = [
                replay(p, row, j, job, base[j], domain, i % 32 == 0 and j == ids[0]) for j in ids
            ]
            save(path, dict(template, prefixes=rows, sha256=fingerprint(rows)))
        block = study.read(path)
        short = block["prefixes"]
        if block != dict(template, prefixes=short, sha256=fingerprint(short)):
            raise ValueError("Changed motor prefix")
        board = {}
        extra = 0
        for j, trials in zip(ids, short, strict=True):
            for h, length in enumerate((4, job["pitches"] // 2)):
                tests = [case[h] for case in trials]
                study.check(p, row, sizes, "test", j, dict(job, pitches=length), tests)
                if i % 32 == 0 and j == ids[0]:
                    controls += len(tests)
                    extra += sum(t["steps"] for t in tests)
            board[j] = []
            for cases, long in zip(trials, base[j], strict=True):
                if len(cases) != 2 or any(
                    t["steps"] != min(long["steps"], t["requested_steps"]) for t in cases
                ):
                    raise ValueError("Wrong prefix length")
                board[j].append([t["failures"] for t in (*cases, long)])
        return board, digest(path), controls, extra

    panels = []
    checks = steps = 0
    hashes = []
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        for i, (board, sha, n, extra) in enumerate(pool.map(one, data["rows"])):
            panels.append(board)
            hashes.append(sha)
            checks += n
            steps += extra
            if (i + 1) % 16 == 0:
                print("Verified", i + 1, "requests", flush=True)
    if checks != 32 or len(panels) != 128:
        raise ValueError("Incomplete duration checks")
    report = dict(
        inputs=stamp,
        replays=data["totals"]["test"],
        receipts=fingerprint(hashes),
        independent_checks=checks,
        independent_steps=steps,
    )
    for name, reverse in (("familiar", False), ("reversed", True)):
        group = [
            i
            for i, r in enumerate(data["rows"])
            if (r["request"]["window"]["pair"] == "S16-S8") == reverse
        ]
        answer = summarize(data["choices"], panels, group, p["conditions"])
        for method, metrics in answer.items():
            expected = primary[name]["policies"][method]
            if metrics["total"]["two"] != expected["passes"] or any(
                result["two"] != expected["duty_passes"][key]
                for key, result in metrics["duties"].items()
            ):
                raise ValueError("Different full-duration passes")
        report[name] = answer
    if workers:
        save(REPORT, report)
    if study.read(REPORT) != report:
        raise ValueError("Timing report changed")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, choices=range(1, 13), help="Omit to recheck the recorded prefixes"
    )
    result = measure(parser.parse_args().workers or 0)
    print(result["familiar"]["league4"]["total"])
