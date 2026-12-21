"""Resimulate a balanced subset of held-out drive choices over a full engagement cycle."""

import argparse
import hashlib
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears import transfer

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/transfer"))
    p.add_argument("--config", type=Path, default=Path("configs/transfer.json"))
    p.add_argument("--language", type=Path, default=Path("runs/continuation/gpt-oss"))
    p.add_argument("--editor", type=Path, default=Path("runs/editor"))
    p.add_argument("--source", type=Path, default=Path(".local/trial/drive/test.parquet"))
    p.add_argument("--revision", type=Path, default=Path("reports/revision-test.json"))
    p.add_argument(
        "--export", type=Path, help="Stage the complete measurement table in a new directory"
    )
    p.add_argument("--report", type=Path, default=Path("reports/transfer.json"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--combine",
        action="store_true",
        help="Recheck all finished partitions and create a common report",
    )
    p.add_argument("--verify", action="store_true", help="Review existing measurements only")
    p.add_argument(
        "--prepare", action="store_true", help="Write the locked simulation inputs and exit"
    )
    p.add_argument(
        "--partition",
        nargs=2,
        type=int,
        metavar=("START", "STOP"),
        help="Run a zero-based, half-open interval of requests",
    )
    p.add_argument("--plan-sha256", help="Use a precomputed plan for one partition")
    a = p.parse_args()
    if a.export and (a.partition or a.prepare):
        p.error("All partitions are needed to export the measurements")
    if a.workers < 1:
        p.error("A positive number of workers is required")
    if (
        a.plan_sha256
        and not a.partition
        or sum(map(bool, (a.prepare, a.partition, a.verify, a.combine))) > 1
    ):
        p.error("Use a saved plan for one partition only. Choose one execution mode")
    config = transfer.read(a.config)
    plan = (
        transfer.read_plan(a.root, config, a.plan_sha256)
        if a.plan_sha256
        else transfer.prepare(config, a.language, a.editor, a.source, a.revision)
    )
    if a.prepare:
        print(len(plan["requests"]), "requests", transfer.write_plan(a.root, plan))
        raise SystemExit()
    if a.partition:
        begin, end = a.partition
        if not 0 <= begin < end <= len(plan["requests"]):
            p.error("Partition outside the declared set of requests")
        data, _ = transfer.run(plan, a.root, a.workers, subset=range(begin, end))
        print("Verified", len(data), "distinct placements on", end - begin, "requests")
        raise SystemExit()
    data, builds = transfer.run(plan, a.root, 0 if a.verify or a.combine else a.workers)
    results = transfer.summarize(plan, data)
    results["recipe"] = digest(a.root / "recipe.json")
    files = [a.root / "runs" / f"{i:03d}-{move}.json" for i, move in sorted(data)]
    results["measurements_sha256"] = hashlib.sha256(
        "".join(digest(f) for f in files).encode("ascii")
    ).hexdigest()
    results["builds"] = [
        dict(build=b, requests=[k for k, v in builds.items() if v == b])
        for b in {tuple(sorted(v.items())): v for v in builds.values()}.values()
    ]
    if a.verify:
        if transfer.read(a.report) != results:
            raise ValueError("Different full-cycle results")
    else:
        atomic_json(a.report, results)
    if a.export:
        from atompile.cycles import build

        build(a.export, plan, data, results)
    for name, metrics in results["policies"].items():
        o = metrics["overall"]
        print(name, o["passed"], "of", o["attempts"], round(o["unconditional_delivery"], 5))
    print(results["contrasts"]["self_play_vs_supervised"]["delivery"])
