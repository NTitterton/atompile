"""Calibrate coupled flexible contact on the original S8 and the reference H16."""

import argparse
import json
from pathlib import Path

from nanollm.workshop import loaded_pair as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=p.stationary.SHARED)
    parser.add_argument("--out", type=Path, default=p.PILOT)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--state-reserve-gb", type=float, default=10.0)
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.states.is_symlink():
        parser.error("Unexpected state folder")
    a.states.mkdir(parents=True, exist_ok=True)
    path = a.states / "reference.bin"
    if any(q.is_symlink() or q.exists() != a.verify for q in (a.out, path)):
        parser.error("Choose fresh paths or compare an existing pair")
    p.d.f.budget(a.states, a.state_reserve_gb, 1_000_000)
    p.d.f.budget(a.out.parent, a.reserve_gb, 120_000)
    data, raw = p.reference(a.library)
    if raw is None:
        raise ValueError("Unusable calibration")
    if a.record:
        with path.open("xb") as f:
            f.write(raw)
        with a.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    if path.read_bytes() != raw or p.d.read(a.out) != data:
        raise ValueError("Control did not repeat")
    print("control", p.digest(a.out))


if __name__ == "__main__":
    main()
