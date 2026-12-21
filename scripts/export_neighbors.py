"""Rebuild the eight-neighbor regressor from the training split alone."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.library import arena, design, physical
from nanollm.synthesis import space


def encode(root, sha, settings, *, powered=False):
    """Retain only the individual training inputs and the 16 output utilities."""
    prompts, scores = arena.game_files(root, "train", sha, powered=powered)
    receipt = physical.read(root / "manifest.json")
    if receipt.get("version") == "whole-program-tables-v1":
        folder = root
        expected = receipt["provenance"]["library.json"]
    elif receipt.get("version") == "powered-tables-v1":
        folder = root
        expected = receipt["proofs"]["library.json"]
    else:
        relative = "provenance/powered" if powered else "provenance/library"
        folder = root / relative
        expected = receipt["files"][relative + "/library.json"]["sha256"]
    if digest(folder / "library.json") != expected:
        raise ValueError("Unexpected program menu")
    menu = design.metadata(folder)["archive"]
    train = arena.Arena.open(root, "train", sha=sha, powered=powered)
    vectors = []
    for r in sorted(train.observations, key=lambda x: x.request_id):
        w = space.Window(r.pair, r.span, r.axial, r.load, r.pitch)
        legal = tuple(tuple(space.program_codes(p)) for p in physical.programs(w, menu))
        if r.programs != legal:
            raise ValueError("Program order has changed")
        values = [train.utility(r, i) for i in range(arena.N)]
        vectors.append(
            [r.request_id, r.pair, r.span, r.axial, r.load, r.pitch, r.support, r.goal, values]
        )
    if len(vectors) != 6912:
        raise ValueError("Incomplete supervision set")
    data = dict(
        version="gear-motor-lookup-v1" if powered else "gear-lookup-v1",
        config=physical.read(settings),
        source={
            path.name: digest(path) for path in (prompts[0], scores[0], folder / "library.json")
        },
        archive=menu,
        vectors=vectors,
    )
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True, help="Trusted SHA-256 of the input manifest")
    p.add_argument("--settings", type=Path, default=Path("configs/library-neighbors.json"))
    p.add_argument("--powered", action="store_true", help="Use steady-torque training scores")
    targets = p.add_mutually_exclusive_group(required=True)
    targets.add_argument("--output", type=Path)
    targets.add_argument("--check", type=Path)
    args = p.parse_args()
    raw = encode(args.root, args.sha256, args.settings, powered=args.powered)
    if args.check:
        with gzip.open(args.check, "rb") as stream:
            if stream.read(len(raw) + 1) != raw:
                raise ValueError("Different lookup model")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=6, mtime=0))
    print(hashlib.sha256(raw).hexdigest(), len(raw), "uncompressed bytes")


if __name__ == "__main__":
    main()
