"""Compare a pair in contact with the same pair separated beyond every cutoff."""

import argparse
from pathlib import Path

from atompile import contact_bending as m
from atompile.fetch import digest
from nanollm.workshop import contact_bending as test

if __package__:
    from . import peak_contacts as peaks
else:
    import peak_contacts as peaks


sim = test.sim
source, op, encode = peaks.store, peaks.op, peaks.encode
BASE = Path("reports/separated-gears.json")
ATOMS = Path("reports/separated-gears.json.gz")
OUT = Path("reports/contact-bending.json")
RAW = Path("reports/contact-bending.json.gz")
CFG = Path("configs/contact-bending.json")
LIMIT = 8_000_000


def study():
    cfg = op.cycles.s.validate(CFG, m.PIN)
    if any(Path(p).is_symlink() or digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("Changed separated reference inputs")
    return cfg, dict(
        version=cfg["version"],
        protocol=m.PIN,
        runner=digest(Path(__file__)),
        score=digest(Path(m.__file__)),
        solver=digest(Path(test.__file__)),
    )


def run_id(args, db):
    cfg, meta = study()
    trial = op.cycles.s.validate(peaks.REPORT, args.measured)
    if (
        db.sha256 != args.manifest
        or m.held.grade(db)["valid"] != trial["valid"]
        or list(m.held.rows(db, "study", "practice"))[0]["results_json"] != peaks.REPORT.read_text()
    ):
        raise ValueError("Different Peak Contacts observations")
    return cfg, dict(**meta, dataset=db.sha256, measurements=args.measured)


def compare(file, value, new):
    if new:
        source.save(file, value, LIMIT)
    if encode(source.read(file, LIMIT)) != encode(value):
        raise ValueError(f"Different measurements in {file}")


def references(shapes, cfg, meta, mode, engine, library):
    write = mode == "reference"
    again = mode == "repeat-reference"
    if write or again:
        items = {}
        order = list(m.KEYS)
        for key in reversed(order) if again else order:
            items[key] = test.relax(engine, library, shapes, key)
            print(mode, key, items[key]["sha256"], flush=True)
        batch = [items[key] for key in order]
        compare(ATOMS, batch, write)
    else:
        batch = source.read(ATOMS, LIMIT)
    score, points = m.reference(shapes, batch, cfg)
    doc = dict(**meta, archive=digest(ATOMS), payload=m.held.score.stamp(batch), **score)
    op.write_once(BASE, encode(doc), not write)
    if write or again:
        print("Separated", digest(BASE), score["issues"], score["spacings"], score["driver_A"])
    return doc, points


def reversed_states(db, shapes, contacts):
    """Read small batches in reverse without retaining a full table of coordinates."""
    done = 0
    n = db.counts["states"]["relaxed"]
    for end in range(n, 0, -8):
        start = max(end - 8, 0)
        batch = list(m.held.rows(db, "states", "relaxed", offset=start, take=end - start))
        for state in reversed(batch):
            row = contacts[state["id"]]
            if row["relaxed_row"] != n - 1 - done:
                raise ValueError("Unexpected reverse state order")
            yield m.held.restore(shapes, row, "relaxed", state)
            done += 1
    if done != n:
        raise ValueError("Missing endpoint")


def measure(args, db, shapes, cfg, meta, reference, engine):
    if digest(BASE) != args.separated:
        raise ValueError("Wrong separated reference")
    data, points = reference
    if data["issues"]:
        raise ValueError("An isolated reference failed")
    contacts = list(m.held.contacts(db))
    records = [m.excluded(row) if not row["valid"] else None for row in contacts]
    observed = source.read(RAW, LIMIT) if args.mode == "check" else None
    states = (
        reversed_states(db, shapes, contacts)
        if args.mode == "repeat"
        else m.held.states(db, "relaxed")
    )
    for j, sample in enumerate(states):
        i = sample.row["id"]
        if not sample.row["valid"]:
            continue
        separated = (
            test.check(engine, args.library, sample)
            if observed is None
            else observed[i]["separated"]
        )
        near = m.displacements(sample, points, cfg)
        records[i] = m.calculation(sample, separated, data, near, cfg)
        if (j + 1) % 32 == 0:
            print(args.mode, j + 1, "of", db.counts["states"]["relaxed"], flush=True)
    report = m.paired(contacts, records)
    write = args.mode == "measure"
    compare(RAW, records, write)
    doc = dict(
        **meta,
        reference=args.separated,
        archive=digest(RAW),
        payload=m.held.score.stamp(records),
        **report,
    )
    op.write_once(OUT, encode(doc), not write)
    print(digest(OUT), report["valid"], report["negative"][:5], report["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("reference", "repeat-reference", "validate", "measure", "repeat", "check")
    )
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--measured", required=True, help="SHA-256 of peak-contacts.json")
    parser.add_argument("--separated", help="SHA-256 of separated-gears.json")
    parser.add_argument("--reserve-gb", type=float, default=8)
    parser.add_argument("--library", type=Path, default=sim.engine.SHARED)
    args = parser.parse_args()
    if args.mode in ("reference", "measure"):
        peaks.f.budget(OUT.parent, args.reserve_gb, 3 * LIMIT)
        outputs = (BASE, ATOMS) if args.mode == "reference" else (OUT, RAW)
        if any(p.exists() or p.is_symlink() for p in outputs):
            parser.error("Choose a fresh destination or check saved outputs")
    db = m.held.evidence(args.folder, sha256=args.manifest)
    cfg, meta = run_id(args, db)
    shapes = m.held.library(db)
    engine = (
        None
        if args.mode in ("check", "validate")
        else sim.configure(peaks.inputs()[0], args.library)
    )
    primary = references(shapes, cfg, meta, args.mode, engine, args.library)
    if args.mode in ("measure", "repeat", "check"):
        measure(args, db, shapes, cfg, meta, primary, engine)
    elif args.mode == "validate":
        print(digest(BASE), primary[0]["issues"])


if __name__ == "__main__":
    main()
