"""Reproduce the feedback policy test and take its declared subset through full turns."""

import argparse
import hashlib
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears import transfer
from nanollm.revision import outcomes
from nanollm.revision import questions as q
from nanollm.revision.outcomes import CYCLES, TEST

REPORT = Path("reports/revision.json")
LONG = Path("reports/revision-cycles.json")


def verify_decisions():
    cfg = q.settings()
    lock = q.ROOT / "locked.json"
    choice = q.read(lock)
    rows = q.prepare_test(cfg, lock)
    raw = q.read(TEST / "result.json")
    scored = q.read(TEST / "scored.json")
    if (
        choice != raw["selection"]
        or raw["inputs"]["lock"] != digest(lock)
        or digest(q.QUESTIONS / "test.json") != raw["inputs"]["questions"]
        or any(digest(TEST / k) != h for k, h in raw["files"].items())
        or any(r.id != p["id"] for r, p in zip(rows, scored, strict=True))
        or {key for row in scored for key in row["results"]} != set(cfg["test"]["policies"])
    ):
        raise ValueError("Changed revision proposals or test inputs")
    proposals = {k: [p["results"][k]["actions"] for p in scored] for k in cfg["test"]["policies"]}
    summary, again = outcomes.summarize(cfg, rows, proposals, choice["recommended"])
    if raw["summary"] != summary or again != scored:
        raise ValueError("Cannot reproduce the revision decisions")
    plan = outcomes.cycle_plan(rows, again, raw)
    if q.read(CYCLES / "recipe.json") != plan:
        raise ValueError("Full-cycle subset or selected placements changed")
    return plan, dict(**raw, config=cfg, source=digest(TEST / "result.json"))


def results(plan, data, builds):
    stats = transfer.summarize(plan, data)
    stats["recipe"] = digest(CYCLES / "recipe.json")
    files = [CYCLES / "runs" / f"{i:03d}-{move}.json" for i, move in sorted(data)]
    stats["measurements_sha256"] = hashlib.sha256(
        "".join(digest(f) for f in files).encode("ascii")
    ).hexdigest()
    stats["builds"] = [
        dict(build=b, requests=[k for k, v in builds.items() if v == b])
        for b in {tuple(sorted(v.items())): v for v in builds.values()}.values()
    ]
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--partition", nargs=2, type=int, metavar=("START", "STOP"))
    p.add_argument("--plan-sha256")
    p.add_argument("--combine", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    if (
        a.workers < 1
        or bool(a.partition) != bool(a.plan_sha256)
        or sum(map(bool, (a.partition, a.combine, a.verify))) > 1
        or a.partition
        and a.export
    ):
        p.error("Use a pinned plan for partitions, and export only the complete study")
    if a.partition:
        cfg = outcomes.cycle_config(q.settings())
        plan = transfer.read_plan(CYCLES, cfg, a.plan_sha256)
        start, stop = a.partition
        if not 0 <= start < stop <= len(plan["requests"]):
            p.error("Invalid request interval")
        data, _ = transfer.run(plan, CYCLES, a.workers, subset=range(start, stop))
        print("Verified", len(data), "placements")
        return
    plan, short = verify_decisions()
    data, builds = transfer.run(plan, CYCLES, 0 if a.verify or a.combine else a.workers)
    long = results(plan, data, builds)
    for path, report in ((REPORT, short), (LONG, long)):
        if not a.verify and not path.exists():
            atomic_json(path, report)
        if q.read(path) != report:
            raise ValueError(f"Changed test report {path}")
    if a.export:
        from atompile.revisions import build

        build(a.export, plan, data, short, long)
    for name, r in long["policies"].items():
        d = r["overall"]
        print(name, d["passed"], "of", d["attempts"], round(d["unconditional_delivery"], 6))
    print(long["contrasts"]["recommended_vs_ranking"]["delivery"])


if __name__ == "__main__":
    main()
