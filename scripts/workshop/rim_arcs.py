"""Test localized compliance and recovery at each of eight free rim sectors."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from atompile import free_states
from atompile import rim_arcs as test
from atompile.fetch import digest

if __package__:
    from . import reinforce_response as first
    from . import release_rim as sim
else:
    import reinforce_response as first
    import release_rim as sim

p = sim.p
rig = p.rig
encode = sim.encode
PIN = "0803b4b35c189867c1e357a965858b483c7858887375670a001bc4cc4a97e296"
CONFIG = Path("configs/rim-arcs.json")
PLAN = Path("reports/rim-arcs-plan.json")
OUT = Path("reports/rim-arcs.json")
RAW = Path("reports/rim-arcs.json.gz")
ROOT = Path("runs/rim-arcs")
CAP = 8_000_000


def settings():
    cfg = first.read(CONFIG, PIN)
    limits = sim.lab.settings(cfg["flex"])["limits"]
    if (
        cfg["recovery"] != sim.PIN
        or cfg["arcs"] != list(test.ARCS)
        or cfg["loads_pN_nm"] != list(test.LOADS)
        or cfg["band_mdeg"] != list(test.BAND)
        or cfg["energy_eV"] != sim.returns.ENERGY
        or cfg["site_A"] != sim.returns.THRESHOLDS[1]
        or list(cfg["bodies"]) != list(test.BODIES)
    ):
        raise ValueError("Different arc tests")
    return cfg, limits


def fleet(cfg):
    nomination = first.n.read(cfg["nomination"])
    results = first.read(Path("reports/reinforce-results.json"), cfg["results"])
    original = first.read(Path("reports/lighter-response.json"), cfg["earlier"])
    before = first.old.old
    previous, rows = before.drawings(before.plan())
    name = "240317-refresh-296"
    keys = cfg["bodies"]
    if (
        results["choices"] != cfg["nomination"]
        or results["lightest"] != keys["reinforced"]
        or keys["parent"] != nomination["slots"]["240317-refresh-434.gain/immediate"]["0"]
        or keys["previous"] != original["drawings"][name]["carbon_sha256"]
        or rows[name] != original["drawings"][name]
        or original["judgments"][name]["status"] != "passed"
    ):
        raise ValueError("Unexpected parent or reference")
    machines = {
        k: first.old.part(nomination["finalists"][keys[k]]["body"])
        for k in ("parent", "reinforced")
    }
    machines["previous"] = previous[name]
    return machines


def plan():
    cfg, limits = settings()
    rotors = fleet(cfg)
    support = None
    roster = {}
    driver = first.r.c.stock()[0]
    for name, rotor in rotors.items():
        contacts = [p.panel.common(p.model.Fixture.build(rotor, j)) for j in test.ARCS]
        if support is None:
            support = contacts
        if support != contacts:
            raise ValueError("Different load vectors or hub")
        roster[name] = dict(
            identity=cfg["bodies"][name],
            signature=rig.f.signature(rotor),
            atoms=len(rotor.atoms),
            pair_mDa=first.r.c.mass(driver.atoms) + first.r.c.mass(rotor.atoms),
        )
    return dict(
        version=cfg["version"],
        rules=PIN,
        limits=limits,
        roster=roster,
        contacts=support,
        source=p.evidence(),
        modules={
            Path(m.__file__).name: digest(Path(m.__file__))
            for m in (
                sim,
                first,
                test,
                test.flex,
                test.recovery,
                free_states,
                free_states.gear_states,
            )
        },
        runner=digest(Path(__file__)),
    ), rotors


def stopped(why):
    return dict(record=None, audit=None, failure=why)


def solve(
    engine,
    library,
    rotor,
    frame,
    metric,
    start,
    nominal,
    folder,
    label,
    sector,
    reference=None,
    loaded=None,
):
    path = folder / (label + ".bin")
    try:
        _, row = p.original.reading(engine, library, frame, metric, start, nominal, path)
    except ValueError as error:
        if str(error) not in sim.lab.FAILURES or path.is_symlink() or path.exists():
            raise
        return stopped(str(error)), None
    state = p.positions(folder, path.name, row, len(frame.z))
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    if loaded is None:
        base = state if reference is None else reference[0]
        audit = free_states.compare(z, x, sector, row, state, base[:, :3])
        _, field = free_states.field(z, x, sector)
        audit["axial_pN_nm"] = float(
            np.cross(state[:, :3], field * (nominal / free_states.EV_TO_PN_NM)).sum(0)[2]
            * free_states.EV_TO_PN_NM
        )
    else:
        audit = sim.returns.contrast(
            z, x, sector, reference[0], loaded[0], state, reference[1], loaded[1], row
        )
    audit.update(p.inspect(engine, library, rotor, row, state))
    return dict(failure=None, record=row, audit=audit), state


def files(record):
    expected = set()
    if record["zero"]["record"]:
        expected.add("zero.bin")
    for label, row in record["loads"].items():
        if row["record"]:
            expected.add(label + ".bin")
            if row["release"]["record"]:
                expected.add(label + ".off.bin")
    return expected


def run_one(engine, library, rotor, folder, reverse):
    if folder.is_symlink():
        raise ValueError("Refusing linked states")
    folder.mkdir(mode=0o700, exist_ok=True)
    first_frame = p.model.Fixture.build(rotor, 0)
    metric = p.scale.metric(first_frame)
    zero, base = solve(engine, library, rotor, first_frame, metric, None, 0, folder, "zero", 0)
    rows = {}
    for j in reversed(test.ARCS) if reverse else test.ARCS:
        frame = p.model.Fixture.build(rotor, j)
        if any(
            not np.array_equal(getattr(frame, k), getattr(first_frame, k))
            for k in ("x", "z", "hub", "bonds", "order")
        ):
            raise ValueError("Changed geometry")
        for nominal in reversed(test.LOADS) if reverse else test.LOADS:
            label = f"{j}.{nominal}"
            if base is None:
                rows[label] = dict(**stopped("No common zero"), release=None)
                continue
            ref = (base, zero["record"])
            entry, held = solve(
                engine,
                library,
                rotor,
                frame,
                metric,
                base[frame.order, :3],
                nominal,
                folder,
                label,
                j,
                ref,
            )
            release = None
            if held is not None:
                release, _ = solve(
                    engine,
                    library,
                    rotor,
                    frame,
                    metric,
                    held[frame.order, :3],
                    0,
                    folder,
                    label + ".off",
                    j,
                    ref,
                    (held, entry["record"]),
                )
            rows[label] = dict(**entry, release=release)
        print(folder.name, "checked" if reverse else "measured", len(rows), "of 32", flush=True)
    info = dict(zero=zero, loads=rows)
    if {x.name for x in folder.iterdir()} != files(info):
        raise ValueError("Unexpected output files")
    return info


def audit(folder, records, back):
    if folder.is_symlink() or {f.name for f in folder.iterdir()} != set(test.BODIES):
        raise ValueError("Incomplete measurements")
    for name, doc in records.items():
        root = folder / name
        if root.is_symlink() or {f.name for f in root.iterdir()} != files(doc):
            raise ValueError("Different states")
        for stem in files(doc):
            key = stem.removesuffix(".bin")
            point = doc["zero"] if key == "zero" else doc["loads"][key.removesuffix(".off")]
            if key.endswith(".off"):
                point = point["release"]
            path = root / stem
            if path.is_symlink() or digest(path) != point["record"]["state_sha256"]:
                raise ValueError("Wrong state")
            if back:
                prior = folder.parent / "first" / name / stem
                if prior.is_symlink() or path.read_bytes() != prior.read_bytes():
                    raise ValueError("Changed measurement")


def collect(args, rotors):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Unexpected library")
    rig.accessible(args.root, False, args.state_reserve_gb)
    folder = args.root / ("second" if args.verify else "first")
    rig.accessible(folder, False, args.state_reserve_gb)
    rig.f.budget(folder, args.state_reserve_gb, 130_000_000)
    engine = rig.Simulator.local()
    doc = {}
    for name in reversed(test.BODIES) if args.verify else test.BODIES:
        doc[name] = run_one(engine, args.library, rotors[name], folder / name, args.verify)
    data = {name: doc[name] for name in test.BODIES}
    audit(folder, data, args.verify)
    if args.verify:
        audit(args.root / "first", data, False)
    return data


def archive(records, record):
    if RAW.is_symlink():
        raise ValueError("Unexpected archive")
    if record:
        raw = encode(records)
        if len(raw) > CAP:
            raise ValueError("Oversized result")
        rig.save(RAW, gzip.compress(raw, compresslevel=6, mtime=0))
    with gzip.open(RAW, "rb") as stream:
        payload = stream.read(CAP + 1)
    if (
        len(payload) > CAP
        or encode(json.loads(payload)) != payload
        or records is not None
        and encode(records) != payload
    ):
        raise ValueError("Inconsistent readings")
    return json.loads(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "run"))
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--state-reserve-gb", type=float, default=1)
    parser.add_argument("--reserve-gb", type=float, default=1)
    g = parser.add_mutually_exclusive_group(required=True)
    for name in ("record", "verify", "check"):
        g.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    rig.f.budget(PLAN.parent, args.reserve_gb, 10_000_000)
    if args.phase == "plan":
        if args.plan or args.check or args.record == PLAN.exists():
            parser.error("Record a new plan or verify the existing one")
        info, _ = plan()
        rig.save(PLAN, encode(info))
        print(digest(PLAN))
        return
    info = first.read(PLAN, args.plan)
    if OUT.is_symlink() or args.record == OUT.exists():
        parser.error("Record a new study or verify an existing one")
    data = None
    if args.check:
        _, limits = settings()
        if limits != info["limits"] or info["rules"] != PIN:
            raise ValueError("Changed limits")
    else:
        expected, rotors = plan()
        if expected != info:
            raise ValueError("Different fleet")
        data = collect(args, rotors)
    rows = archive(data, args.record)
    report = dict(
        version="rim-arcs-results-1",
        plan=args.plan,
        raw=digest(RAW),
        measured=sum(len(files(x)) for x in rows.values()),
        **test.report(rows, info["limits"]),
    )
    if args.record:
        rig.save(OUT, encode(report))
    if OUT.read_bytes() != encode(report):
        raise ValueError("Different result")
    print(digest(OUT))


if __name__ == "__main__":
    main()
