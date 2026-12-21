"""Package or verify the matched constant torque and traveling support experiment."""

import argparse

from atompile import coupled, radial, torque
from atompile.fetch import atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        info = coupled.validate(coupled.ROOT, torque.ROOT, radial.ROOT)
        result = info["report"]
        if coupled.study.read(coupled.REPORT) != result:
            raise ValueError("Different published comparison")
    else:
        result = coupled.build()
        atomic_json(coupled.REPORT, result)
    print(result["trials"], result["primary"])
