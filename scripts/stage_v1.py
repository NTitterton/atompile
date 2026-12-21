"""Assemble all audited v1 tables. Use package_release.py for a smaller build."""

import argparse
import json
from pathlib import Path

from atompile import v1

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", nargs="?", type=Path, default=v1.DEFAULT)
    p.add_argument("--missing", action="store_true", help="List absent paths without staging")
    a = p.parse_args()
    if a.missing:
        missing = [path for path in v1.required() if not path.exists()]
        for path in missing:
            print(path)
        print(len(missing), "required locations absent")
    else:
        print(json.dumps(v1.build(a.dest), indent=2))
