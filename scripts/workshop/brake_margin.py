"""Measure, repeat or inspect the prescribed reverse start."""

import argparse
import json

from atompile.fetch import atomic_json
from nanollm.workshop import brake_margin as m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("record", "verify", "check"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=1)
    a = parser.parse_args()
    if m.OUTPUT.is_symlink() or (a.record == m.OUTPUT.exists()):
        raise ValueError("Use a fresh path to record and an existing one to check or repeat")
    m.f.budget(m.OUTPUT.parent, a.reserve_gb, 2_000_000)
    r = m.report(verify=a.verify, check=a.check)
    if a.record:
        atomic_json(m.OUTPUT, r)
    if m.f.c.encode(r) != m.f.c.encode(json.loads(m.OUTPUT.read_bytes())):
        raise ValueError("Different measurements or derived results")
    print("launches", r["launches"], "steps", r["steps"])


if __name__ == "__main__":
    main()
