"""Package full-precision loading and release states for the offline gallery."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import released_shape as shape
from atompile.fetch import digest

RAW = Path("reports/released-shape.json.gz")
OUT = Path("reports/released-shape.json")
STEPS = Path("reports/load-steps.json")
PATHS = Path("reports/load-steps.json.gz")
PIN = "627b9cdac58955e61f95ddea16fe2594ed5171138b132e5c3f4f3b4f2ed1e399"
FILE = Path("site/released.js")
REVIEW = Path("reports/gallery-returns.json")
PREFIX = b"window.nanoReturns = "
LIMIT = 8_000_000


def source(path, pin):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > LIMIT
        or digest(path) != pin
    ):
        raise ValueError("Different source")
    if path.suffix == ".gz":
        with gzip.open(path) as stream:
            data = stream.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("Oversized trajectories")
    else:
        data = path.read_bytes()
    return json.loads(data)


def encode(doc):
    return json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def bundle():
    cfg = shape.plan()
    report = source(OUT, PIN)
    values = source(RAW, report["raw"])
    old = source(PATHS, cfg["states"])
    summary = source(STEPS, cfg["source"])
    if (
        report["plan"] != shape.PIN
        or report["analysis"] != digest(Path(shape.__file__))
        or not report["comparison"]["shared"]
    ):
        raise ValueError("Different release protocol")
    current = shape.grade(cfg, values, old)
    if any(encode(report[k]) != encode(v) for k, v in current.items()):
        raise ValueError("Different atomic measurements")
    part, states = shape.decode(values, cfg, current["states"])
    base = states["zero"][:, :3]
    affected = []
    trials = []
    for key in shape.labels(cfg):
        kind, direction = key.split(".")
        entry = summary["results"][cfg["gear"]][kind][direction]
        shift = shape.distances(base, states[key][:, :3])
        subset = np.flatnonzero(shift >= 0.05).tolist()
        for name in (key, key + ".on"):
            if name not in report["profiles"]:
                raise ValueError("Missing displacement statistics")
        if key in cfg["misses"]:
            affected.append(subset)
        elif subset or not all(entry["back"]["passes"]):
            raise ValueError("Control did not return")
        trials.append(
            dict(
                key=key,
                levels=[row["load"] for row in entry["readings"]],
                twist_mdeg=entry["along_mdeg"],
                return_eV=entry["back"]["change_eV"],
                returned=all(entry["back"]["passes"]),
                passed=entry["passed"],
            )
        )
    if len(affected[0]) != 86 or any(a != affected[0] for a in affected):
        raise ValueError("Expected the same shifted sites")
    group = base[affected[0]]
    close = np.zeros(len(base), bool)
    for p in group:
        close |= np.linalg.norm(base - p, axis=1) <= 4
    context = np.flatnonzero(close).tolist()
    if len(context) != 169:
        raise ValueError("Different patch")
    atoms = len(base)
    doc = dict(
        version="gallery-returns-1",
        source=PIN,
        drawing=cfg["gear"],
        atoms=atoms,
        trials=trials,
        profiles=report["profiles"],
        sites=affected[0],
        context=context,
        states=values["states"],
        hashes=report["states"],
        numbers=values["drawing"]["numbers"],
        bonds=values["drawing"]["bonds"],
    )
    data = PREFIX + encode(doc) + b";\n"
    if len(data) > LIMIT or b"<" in data:
        raise ValueError("Unexpected asset size or content")
    proof = dict(
        source=PIN,
        plan=shape.PIN,
        archive=report["raw"],
        builder=digest(Path(__file__)),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        atoms=atoms,
        bonds=len(part.bonds),
        states=len(states),
        cases=len(trials),
        sites=len(affected[0]),
        context=len(context),
    )
    return data, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    args = parser.parse_args()
    data, proof = bundle()
    out = {FILE: data, REVIEW: encode(proof) + b"\n"}
    if any(k.is_symlink() or (args.mode == "record" and k.exists()) for k in out):
        raise ValueError("Need fresh files for a new build")
    for f, body in out.items():
        if args.mode == "record":
            with f.open("xb") as fp:
                fp.write(body)
        if body != f.read_bytes():
            raise ValueError("Changed gallery asset")
    print(proof)


if __name__ == "__main__":
    main()
