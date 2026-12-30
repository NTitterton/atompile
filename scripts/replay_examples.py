"""Replay recorded proposals from original v1 files or the tagged public release."""

import argparse
from pathlib import Path

from nanollm.example_replay import (
    execute,
    indexed,
    main,
    options,
    recording_key,
    verify_contact_records,
)

__all__ = ["indexed", "main", "recording_key", "verify_contact_records"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    pin = p.add_mutually_exclusive_group()
    pin.add_argument("--receipt", type=Path, help="Pin to an existing check_bundle.py report")
    pin.add_argument(
        "--index", type=Path, help="Verify original v1 files against a trusted index without Torch"
    )
    pin.add_argument(
        "--release",
        action="store_true",
        help="Use the installed 1.0.0 registry and private kernels as in nanollm replay",
    )
    execute(p.parse_args())
