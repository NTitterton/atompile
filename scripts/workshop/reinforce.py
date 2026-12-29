"""Run or independently replay the reinforcement search with one CPU per parent."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from nanollm.workshop import reinforce as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if any(p.is_symlink() or p.exists() == args.record for p in [study.RESULT, study.HISTORY]):
        parser.error("Expected two new or two existing files")
    cfg = study.settings()
    first = study.starting(cfg)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        results = workers.map(study.search, [(cfg, k, v) for k, v in first.items()])
        histories = dict(zip(first, results, strict=True))
    data = study.report(histories)
    if args.record:
        with study.HISTORY.open("xb") as f:
            f.write(gzip.compress(study.c.encode(histories), mtime=0))
        with study.RESULT.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    pin = study.digest(study.RESULT)
    if study.c.encode(data) != study.c.encode(study.read(pin)):
        raise ValueError("Different proposals or measurements")
    print(study.RESULT, pin)


if __name__ == "__main__":
    main()
