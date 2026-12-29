"""Build all local two-load torque costs, or repeat the full calculation."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import tooth_loading as t


def main():
    p = ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    p.add_argument("--summary", type=Path, default=t.SUMMARY)
    p.add_argument("--terms", type=Path, default=t.TERMS)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.record:
        if any(path.exists() or path.is_symlink() for path in (a.terms, a.summary)):
            p.error("Use new files for a fresh survey")
        t.m.f.budget(a.terms.parent, a.reserve_gb, 10_000_000)
    v = t.settings()
    meshes = t.split_mesh(t.m.split())
    samples = v["per_pitch"] * v["full_turn_pitches"]
    rows = []
    for i in range(samples):
        rows.append(t.one(meshes, i))
        if (i + 1) % 16 == 0:
            print("completed", i + 1, "of", samples, flush=True)
    if a.record:
        t.record(a.summary, a.terms, rows, a.reserve_gb)
    if t.restore(a.summary, a.terms) != rows:
        raise ValueError("Computed different static errors")
    print("checked", samples, t.digest(a.summary))


if __name__ == "__main__":
    main()
