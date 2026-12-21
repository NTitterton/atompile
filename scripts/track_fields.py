"""Build the response arrays for the two-track design game, without any held-out load cases."""

import argparse

from nanollm.gears import response

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    response.run(verify_only=p.parse_args().verify)
