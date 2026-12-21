"""Run the constant-torque and radial-motion study from the original control files."""

import argparse

from nanollm.transmission import coupled_panel as study

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stop", type=int)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data, proof = study.measure(
        study.ROOT, *study.setup(), workers=0 if a.verify else a.workers, stop=a.stop
    )
    print(len(data), proof)
