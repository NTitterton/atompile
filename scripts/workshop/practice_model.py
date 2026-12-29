"""Measure every designer once per presentation. Check all scores after export."""

from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.rival import league
from nanollm.workshop import practice_model as p

a = p.api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inputs", "record", "check", "replay"))
    parser.add_argument("--rebuild-sha256")
    parser.add_argument("--seal")
    parser.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard-service", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    rows, codec, tensors, plan = p.inputs(args.checkpoints)
    if args.action == "inputs":
        print(plan)
        return
    if not args.rebuild_sha256 or not args.seal:
        parser.error("Supply the model manifest and question or score digest")
    past = None
    if args.action == "record":
        if args.seal != a.s.RECEIPT or any(
            path.exists() or path.is_symlink() for path in (a.RAW, a.REPORT)
        ):
            parser.error("Use the published question seal and a new destination")
        p.cache.budget(a.RAW.parent, args.reserve_gb, 6_000_000)
    else:
        past, old = a.load(args.seal)
    paths, models = p.weights(args.root, args.rebuild_sha256)
    if args.action == "check":
        data, stamp = old, past["prefix"]
    else:
        scores, stamp = p.predict(args.checkpoints, codec, tensors, plan, paths, args.guard_service)
        data = dict(ids=[[q["view"], q["id"]] for q in rows], scores=scores)
    result = p.receipt(rows, data, plan, models, stamp)
    if args.action == "record":
        payload = a.encode(data)
        if len(payload) > 4_000_000:
            raise ValueError("Unexpected score size")
        p.cache.budget(a.RAW.parent, args.reserve_gb, 6_000_000)
        with a.RAW.open("xb") as f:
            f.write(gzip.compress(payload, mtime=0))
        atomic_json(a.REPORT, result)
        past, old = a.load(digest(a.REPORT))
    if past != result or a.encode(data) != a.encode(old):
        raise ValueError("Different practice answers")
    if args.action == "replay":
        proof = dict(
            version="practice-replay-1",
            record=args.seal,
            script=digest(Path(__file__)),
            history=result["history"],
            prefix=stamp,
            decisions=result["decisions"],
            count=result["count"],
            logits=result["logits"],
        )
        league.ensure(a.REPLAY, proof, verify=a.REPLAY.exists())
    print(
        args.action,
        digest(a.REPORT),
        result["count"],
        result["logits"],
        round(time.monotonic() - start, 2),
    )


if __name__ == "__main__":
    main()
