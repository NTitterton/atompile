"""Export the two fixed, 57-atom contacts for use without a simulator."""

import argparse
from pathlib import Path

from atompile.contact import keyset, load, reference
from atompile.records import SYMBOLS


def export(root, dest):
    index = load(root / "inputs" / "index.json")
    dest.mkdir(parents=True, exist_ok=True)
    for key in sorted(k for k in keyset() if "-2-" in k):
        data, sha, xyz, _ = reference(root, index, key)
        spec = data["topology"]
        h, parent, near = spec["center"]
        rows = [
            str(len(xyz)),
            f"{key} | angstrom | zero-based H {h}, parent C {parent}, bushing C {near} | "
            f"first {len(spec['source'])} native | source sha256 {sha}",
        ]
        for z, x in zip(spec["numbers"], xyz, strict=True):
            rows.append(SYMBOLS[z] + " " + " ".join(f"{a:.16g}" for a in x))
        path = dest / f"{key}.xyz"
        body = "\n".join(rows) + "\n"
        if path.exists() and path.read_text() != body:
            raise FileExistsError(f"Existing coordinates differ at {path}")
        path.write_text(body)
        print(path, h, parent, near)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("examples/contacts"))
    args = p.parse_args()
    export(args.root, args.dest)
