"""Decode a recorded assembly distribution with and without sampling-prior adjustment."""

import argparse
from pathlib import Path

from nanollm.edit_exposure import recording
from nanollm.synthesis import space, teachers

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brief", type=Path)
    p.add_argument("recorded", type=Path)
    args = p.parse_args()
    moves = recording(teachers.load(args.brief), args.recorded)
    for key in ("original", "adjusted"):
        print(key, *space.program_codes(moves[key]))
