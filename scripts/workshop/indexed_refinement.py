"""Check how closely matching both integration steps reproduces the nine known gears."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import indexed_motion as earlier
import numpy as np

from atompile.fetch import digest
from nanollm.workshop import indexed_refinement as paired

src, sim, encode = earlier.src, earlier.sim, earlier.encode
OUT = Path("reports/indexed-refinement.json")
TAPE = Path("reports/indexed-refinement.json.gz")
PILOT = "0d3957676d856211a8c09b510e34d712c028b4fb88cd6d837c7a98b7cd4139ff"
LIMIT = 1_000_000


def history():
    if digest(earlier.OUT) != PILOT:
        raise ValueError("Changed pilot")
    doc = json.loads(earlier.OUT.read_bytes())
    common = earlier.signature(doc["fields"])
    five = earlier.read()["short_step"]
    if (
        any(doc[k] != v for k, v in common.items())
        or digest(earlier.TAPE) != doc["tape"]
        or sim.fingerprint(five) != doc["hashes"]["short_step"]
    ):
        raise ValueError("Changed interpolator or pilot predictions")
    return doc["fields"], doc["patterns"], five


def read():
    if TAPE.is_symlink() or TAPE.stat().st_size > LIMIT:
        raise ValueError("Invalid refinement record")
    with gzip.open(TAPE, "rb") as f:
        buf = f.read(LIMIT + 1)
    if len(buf) > LIMIT or encode(values := json.loads(buf)) != buf:
        raise ValueError("Invalid refinement table")
    return np.asarray(values, dtype="<f8")


def run(root, fields, words, reverse):
    blocks = src.load(fields, root)
    grid = paired.candidates.reduce_fields(blocks, 1, 1)
    trials = {}
    for w in words[:: -1 if reverse else 1]:
        params = paired.candidates.params(w, rebuild=True)
        trials[w] = paired.trace(grid.prepare(w), params, reverse)
        print("finished", w, flush=True)
    return np.stack([trials[w] for w in words])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=src.ROOT)
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    fields, words, five = history()
    writing = args.mode == "record"
    if writing:
        if any(p.is_symlink() or p.exists() for p in (OUT, TAPE)):
            cli.error("Use fresh records")
        src.f.budget(OUT.parent, args.reserve_gb, 3 * LIMIT)
    finer = read() if args.mode == "check" else run(args.root, fields, words, not writing)
    report = paired.comparison(five, finer, earlier.controls(words), words)
    packed = encode(finer.tolist())
    if len(packed) > LIMIT:
        raise ValueError("Too many estimates")
    if writing:
        src.write_once(TAPE, gzip.compress(packed, mtime=0), False)
    if sim.fingerprint(finer) != sim.fingerprint(read()):
        raise ValueError("Different integration outputs")
    note = dict(
        version="indexed-refinement-1",
        pilot=PILOT,
        tape=digest(TAPE),
        interval_ps=paired.INTERVAL,
        kernel=sim.KERNEL,
        fields=fields,
        scripts={mod.__name__: digest(Path(mod.__file__)) for mod in (paired, paired.candidates)},
        cli=digest(Path(__file__)),
        patterns=words,
        hashes=sim.fingerprint(finer),
        results=report,
    )
    src.write_once(OUT, encode(note), not writing)
    print(digest(OUT), flush=True)


if __name__ == "__main__":
    main()
