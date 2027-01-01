"""Require exact expert reconstruction and old control scores before using the compact baseline."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import inkling_compact as ink


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("record", "verify"))
    p.add_argument("--checkpoints", type=Path, default=ink.backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    path = Path("reports/inkling-compact.json")
    repeat = args.action == "verify"
    if path.is_symlink() or path.exists() != repeat:
        p.error("Use a fresh path to record or an existing file to verify")
    ink.d.settings()
    proof = ink.prove(args.checkpoints, args.guard_service)
    proof["script"] = digest(Path(__file__))
    raw = ink.d.e.files.encode(proof)
    if len(raw) > 50000:
        raise ValueError("Oversized check report")
    if not repeat:
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes() != raw:
        raise ValueError("Changed expert or vocabulary calculation")
    print(digest(path), proof["details"]["checked"], proof["count"])


if __name__ == "__main__":
    main()
