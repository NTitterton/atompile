"""Draw the three precommitted H16 rotors in the same local coordinate frame."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from atompile import resources
from atompile.fetch import digest
from nanollm.workshop import body_cuts

SOURCE = Path("reports/body-search.json")
PIN = "050e72ed3d8c20e2fa64ad77db7eec32d9c5752c01a9659b5300807b2693f1bc"
FILE = Path("examples/assembly/body.html")
LABELS = {"reference": "Original body", "ring": "Regular openings", "selected": "Varied openings"}


def encode(part, caps):
    """Tag new caps and their neighboring carbons. Store sites in solver order."""
    n = len(part.atoms)
    sites = np.empty((n, 4), dtype="<i2")
    sites[:, 0] = part.atoms.numbers
    if caps:
        if not 0 < caps < n or not (sites[-caps:, 0] == 1).all():
            raise ValueError("Missing cap atoms")
        parents, kids = part.bonds[-caps:].T
        if not np.array_equal(kids, np.arange(n - caps, n)) or not (sites[parents, 0] == 6).all():
            raise ValueError("Changed cap order")
        sites[-caps:, 0] = 2
        sites[parents, 0] = 7
    sites[:, 1:] = np.rint(part.atoms.xyz * 500)
    if not np.allclose(sites[:, 1:].astype(float) / 500, part.atoms.xyz, atol=0.001000001, rtol=0):
        raise ValueError("Unrepresentable coordinates")
    return base64.b64encode(sites.tobytes()).decode("ascii")


def payload():
    if digest(SOURCE) != PIN:
        raise ValueError("Changed body measurements")
    doc = json.loads(SOURCE.read_bytes())
    models = []
    for key, title in LABELS.items():
        _, part = body_cuts.recover(doc, key)
        summary = doc[key]
        models.append(
            dict(
                name=title,
                mass=summary["pair_mDa"],
                inertia=summary["moment_Da_A2"],
                atoms=len(part.atoms),
                carbons=summary.get("checks", {}).get("deleted_carbons", 0),
                caps=summary.get("new_caps", 0),
                program=summary.get("slots", []),
                xyz=encode(part, summary.get("new_caps", 0)),
            )
        )
    return dict(pin=PIN, models=models)


def build():
    source = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if "<" in data or source.count("{{DRAWINGS}}") != 1 or source.count("{{CREDIT}}") != 1:
        raise ValueError("Unsafe page")
    return source.replace("{{DRAWINGS}}", data).replace(
        "{{CREDIT}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FILE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    page = build()
    if args.verify:
        if args.out.read_bytes() != page.encode():
            raise ValueError("Different projection")
    else:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(page)
    print(len(page.encode()), digest(args.out))


if __name__ == "__main__":
    main()
