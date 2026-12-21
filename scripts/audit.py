"""Account for every source object, even in a partial local mirror."""

import argparse
from pathlib import Path

from atompile.audit import audit_data
from atompile.cli import DATA, RAW, ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*")
    p.add_argument("--out", type=Path, default=Path("artifacts/inventory"))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--work", type=Path, default=ROOT / "built")
    p.add_argument("--rehash", action="store_true")
    p.add_argument("--require-views", action="store_true")
    p.add_argument("--require-all", action="store_true")
    opts = p.parse_args()
    result = audit_data(
        opts.out,
        opts.raw,
        opts.data,
        opts.work,
        names=opts.names,
        rehash=opts.rehash,
        require_views=opts.require_views,
        require_all=opts.require_all,
    )
    print(result["totals"])
