"""Record a Rebuild panel. The three stages of selection have separate commitments."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import rebuild


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("plan", *rebuild.PANELS))
    p.add_argument(
        "--seal",
        help="Fit SHA-256 for opening, proposed moves for screen, retained machines otherwise",
    )
    p.add_argument("--workers", type=int, default=2, choices=range(1, 17))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--stop", type=int, help="Process this many sites including any saved ones")
    p.add_argument(
        "--verify", action="store_true", help="Read only. Reconstruct assignments and grades"
    )
    a = p.parse_args()
    if a.panel == "plan":
        print(json.dumps({k: rebuild.schedule(k) for k in rebuild.PANELS}, indent=2))
        return
    with nullcontext(None) if a.verify else ThreadPoolExecutor(a.workers) as pool:
        info, _ = rebuild.run(
            rebuild.ROOT, a.panel, seal=a.seal, pool=pool, reserve=a.reserve_gb, stop=a.stop
        )
    if a.panel in rebuild.PUBLISHED and info["count"] == info["schedule"]["count"]:
        dest = rebuild.PUBLISHED[a.panel]
        league.ensure(dest, info, verify=a.verify)
        print(dest, digest(dest))
    print(a.panel, info["launches"], info["steps"], info["receipts"])


if __name__ == "__main__":
    main()
