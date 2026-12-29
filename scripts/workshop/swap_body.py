"""Record or verify the two material-exchange paths from each starting H16."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import swap_search as s

PICK = Path("reports/swap-choices.json")
HISTORY = Path("reports/material-swaps.json.gz")
LIMIT = 25_000_000


def header():
    sources = [s, s.p, s.p.c, s.p.caps, s.p.spring]
    paths = [Path(k.__file__) for k in sources] + [Path(__file__)]
    return dict(
        version=s.settings()["version"], rules=s.PIN, sources={p.name: digest(p) for p in paths}
    )


def study(saved=None):
    cfg = s.settings()
    history = {}
    results = {}
    for seed in cfg["seeds"]:
        key = str(seed)
        history[key] = {}
        results[key] = {}
        for policy in cfg["ordering"]:
            prior = None if saved is None else saved[key][policy]
            chosen, trace = s.run(seed, policy, history=prior)
            s.recover(chosen)
            results[key][policy] = chosen
            history[key][policy] = trace
            print(seed, policy, "complete", flush=True)
    raw = s.p.c.encode(history)
    if len(raw) > LIMIT:
        raise ValueError("Large history")
    r = dict(**header(), sha256=hashlib.sha256(raw).hexdigest(), selection=results)
    return r, raw


def read(path):
    with gzip.open(path, "rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT or s.p.c.encode(json.loads(raw)) != raw:
        raise ValueError("Invalid history")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--decisions", type=Path, default=PICK)
    parser.add_argument("--history", type=Path, default=HISTORY)
    args = parser.parse_args()
    out = args.decisions
    if args.record:
        if out.exists() or args.history.exists() or out.resolve() == args.history.resolve():
            parser.error("Use two fresh paths")
        doc, raw = study()
        with args.history.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        with out.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        raw = read(args.history)
        doc, replay = study(json.loads(raw) if args.check else None)
        if replay != raw or s.p.c.encode(doc) != s.p.c.encode(json.loads(out.read_bytes())):
            raise ValueError("Different material swap")
    print(digest(out))


if __name__ == "__main__":
    main()
