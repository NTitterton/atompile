"""Recover the six original rotor files from the source lock. Copy no CAD programs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import zipfile
from pathlib import Path

from atompile.fetch import digest
from nanollm import demo, reference
from nanollm.gears import parts, turn_live


def extract(source, dest):
    if digest(source) != reference.ARCHIVE_SHA256:
        raise ValueError("Different original archive")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        if (
            hashlib.sha256(archive.read(reference.PREFIX + "LICENSE")).hexdigest()
            != demo.FILES[demo.NOTICE]
        ):
            raise ValueError("Different CAD license")
        for key, (name, _) in parts.PARTS.items():
            blob = archive.read(reference.PREFIX + name)
            path = dest / f"{key}.mmp.gz"
            if hashlib.sha256(blob).hexdigest() != turn_live.CAD[key]:
                raise ValueError("Different CAD")
            if not path.exists():
                with path.open("xb") as target:
                    target.write(gzip.compress(blob, compresslevel=9, mtime=0))
            if turn_live.read_cad(path, key) != blob:
                raise ValueError("Changed contents")
            print(key, len(blob), path.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(".local/raw/diamond.zip"))
    p.add_argument("--dest", type=Path, default=Path("examples/drive"))
    a = p.parse_args()
    extract(a.source, a.dest)
