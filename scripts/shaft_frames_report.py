"""Build or independently check the atomic positions and momenta in the drift comparison."""

import argparse

from atompile import drift_frames

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    info = drift_frames.check() if a.verify else drift_frames.build()
    print(info["frames"], "frames", info["sites"], "atomic states")
