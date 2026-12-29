"""Rebuild, measure, recheck and grade all five-chain deletions."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from atompile import five_chains as fc
from atompile.fetch import digest

if __package__:
    from . import reinforce_response as s
else:
    import reinforce_response as s

n, rig, r = s.n, s.rig, s.r
SPEC = Path("configs/five-chains.json")
PIN = "5ecc58a06234c5dd404559e1246f78a3e1d902229c16da8ca90eb49eed4f669c"
FILES = dict(
    plan=Path("reports/five-chains.json"),
    measure=Path("reports/five-chains-loads.json"),
    audit=Path("reports/five-chains-audit.json"),
    grade=Path("reports/five-chains-results.json"),
)
ROOT = Path("runs/five-chains")
KEY = "updated-240317"


def settings():
    study = s.read(SPEC, PIN)
    for path, expected in study["sources"].items():
        file = Path(path)
        if file.is_symlink() or digest(file) != expected:
            raise ValueError("Changed original repair")
    return study


def location():
    """Obtain the ordered restorations after verifying the full search."""
    study = settings()
    original = n.read(study["sources"][str(n.RESULT)])
    uid = n.settings()["parents"][study["parent"]]
    full = r.read(n.GRADE)["lightest"]
    with gzip.open(n.HISTORY, "rb") as stream:
        data = json.loads(stream.read(15_000_000))[study["parent"]]
    start = original["finalists"][uid]["body"]
    chains = fc.identify(data, start, study, original["finalists"][full]["body"])
    return study, original, start, chains


def plan():
    study, original, start, chains = location()
    controls = set(original["finalists"])
    masks, excluded, finalists = {}, {}, {}
    lattice = n.c.stock()[1]
    for tag in fc.masks():
        body = fc.subset(start, chains, tag)
        uid = body["carbon_sha256"]
        try:
            variant = lattice.build(np.asarray(body["body_carbons"]))
        except n.c.Rejected as err:
            excluded[tag] = str(err)
            continue
        if uid in finalists or uid in controls and body != original["finalists"][uid]["body"]:
            raise ValueError("Changed or repeated subset")
        part = s.old.part(body)
        if len(part.atoms) != len(variant.part.atoms):
            raise ValueError("Unexpected site count")
        masks[tag] = uid
        finalists[uid] = dict(
            body=body,
            mask=tag,
            atoms=len(part.atoms),
            center_change_A=round(variant.checks["center_change_angstrom"], 12),
        )
    known = [k for k, v in masks.items() if v in controls]
    if known != study["known"] or excluded != study["excluded"]:
        raise ValueError("Different controls or rejection")
    return dict(
        version="five-chains-1",
        specification=PIN,
        script=digest(Path(__file__)),
        analysis=digest(Path(fc.__file__)),
        chains=study["chains"],
        known=known,
        excluded=excluded,
        masks=masks,
        finalists=finalists,
    )


def inputs(choices):
    q = s.read(FILES["plan"], choices)
    if n.c.encode(q) != n.c.encode(plan()):
        raise ValueError("Changed subset inventory")
    cfg, _ = rig.inputs()
    solver = rig.header(s.old.old.LIBRARY)
    original = r.read(n.LOADS)
    if solver != original["solver"] or {
        original["drawings"][q["masks"][k]]["key"] for k in q["known"]
    } != {KEY}:
        raise ValueError("Changed fixture")
    drawings = {
        uid: dict(
            key=KEY, pair_mDa=entry["body"]["pair_mDa"], atoms=entry["atoms"], mask=entry["mask"]
        )
        for uid, entry in q["finalists"].items()
    }
    return (
        cfg,
        q,
        dict(
            version="five-chains-static-1",
            choices=choices,
            search=PIN,
            solver=solver,
            program=digest(Path(__file__)),
            sources={
                m.__name__.split(".")[-1]: digest(Path(m.__file__))
                for m in (s, s.old, s.old.old, s.old.results, s.proof, s.base, s.base.state)
            },
            drawings=drawings,
        ),
    )


def check_controls(q, data):
    old = r.read(n.LOADS)
    for k in q["known"]:
        uid = q["masks"][k]
        for field in ("trials", "judgments"):
            if n.c.encode(data[field][uid]) != n.c.encode(old[field][uid]):
                raise ValueError("Earlier control did not reproduce")
    return data


def run(args):
    if args.phase == "plan":
        return plan()
    cfg, q, header = inputs(args.choices)
    if args.phase == "measure":
        return check_controls(q, s.measure(args, cfg, q, header))
    data = check_controls(q, s.read(FILES["measure"], args.loads))
    if n.c.encode(s.combine(cfg, header, data["trials"])) != n.c.encode(data):
        raise ValueError("Unexpected fixture or measurement")
    if args.phase == "audit":
        return s.audit(args, q, data)
    proof = s.read(FILES["audit"], args.audit)
    items = proof["comparison"]["drawings"]
    if n.c.encode(proof) != n.c.encode(s.metadata(args, data, items)):
        raise ValueError("Changed verification")
    return dict(
        version="five-chains-results-1",
        choices=args.choices,
        loads=args.loads,
        audit=args.audit,
        **fc.scores(q, data["judgments"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=FILES)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--state-reserve-gb", type=float, default=10)
    for field in ("choices", "loads", "audit"):
        p.add_argument("--" + field)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    i = list(FILES).index(args.phase)
    if any(bool(x) != (j < i) for j, x in enumerate([args.choices, args.loads, args.audit])):
        p.error("Supply exactly the hashes of preceding phases")
    dest = FILES[args.phase]
    if dest.is_symlink() or dest.exists() == args.record:
        p.error("Record a new file or verify a saved one")
    rig.f.budget(dest.parent, args.reserve_gb, 8_000_000)
    value = run(args)
    rig.save(dest, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
