"""Run the Split Paths finalist and its parent wheels on the Light Drive fixture."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from atompile import split_drive as protocol
from atompile.fetch import digest

if __package__:
    from . import light_drive as drive
    from . import split_loads as signed
else:
    import light_drive as drive
    import split_loads as signed

rule, s = protocol.light, protocol.s
encode, stamp = drive.encode, drive.fingerprint
ARCHIVE = len(s.STARTS) * drive.ARCHIVE


def verify_forces(pin):
    doc = rule.read(s.RESULT, pin)
    picks = s.locked(doc["search"])
    info, _ = signed.geometry(picks)
    raw = signed.op.archive(signed.RAW, None, False)
    expected = dict(
        **signed.identity(doc["search"], picks),
        raw=digest(signed.RAW),
        **signed.evaluate(picks, info, raw, doc["search"]),
    )
    if signed.encode(expected) != s.RESULT.read_bytes():
        raise ValueError("Static panel did not reproduce")
    return doc, picks


def baseline(env, cfg, pin):
    token = cfg["sources"][str(s.e.RESULT)]
    slot = rule.shortlist("evolved", token)
    choice_path = drive.output("evolved", True)
    key = cfg["sources"][str(choice_path)]
    name = slot["selected"]
    if name != cfg["reference"] or slot != rule.read(choice_path, key):
        raise ValueError("Unexpected Evolving Paths nominee")
    drive.install(env, slot, key)
    path = drive.output("evolved")
    original = rule.read(path, pin)
    archive = path.with_suffix(".json.gz")
    data = drive.store.read(archive, drive.ARCHIVE)
    report, pairs = drive.score(env, slot, data)
    if encode(dict(**report, archive=digest(archive))) != encode(original):
        raise ValueError("Different Evolving Paths drive")
    return env.stamp["drawing"], original["result"], pairs


def assembly(name, desc, composition):
    """Recreate exactly the static specimen and check the old motion envelope."""
    old = signed.old
    driver, stock = old.p.c.stock()
    child = stock.build(desc["removed"])
    pair = old.f.parts.Mesh(driver, child.part)
    metadata = old.f.describe(old.f.Rig(name, pair))
    if (
        any(desc[k] != v for k, v in metadata.items())
        or desc["carbon_sha256"] != s.e.cut.edge.stamp(desc["removed"])
        or desc["center_change_A"] != child.checks["center_change_angstrom"]
        or not 0 <= desc["center_change_A"] <= 0.05
        or desc["caps"] != len(child.caps)
        or (*old.p.composition(child.part), metadata["mass_mDa"]) != composition
    ):
        raise ValueError("Unexpected atom identity, chemistry, mass or caps")
    gap, offset, _, _ = rule.drive.location(name, rule.ARM, {name: rule.MOUNT})
    return pair, dict(
        **metadata,
        composition=list(composition[:-1]),
        carbon_sha256=desc["carbon_sha256"],
        center_change_A=desc["center_change_A"],
        caps=desc["caps"],
        box_A=drive.build.motor.dimensions(pair, gap, offset),
    )


def setup(args):
    cfg = protocol.settings()
    doc, picks = verify_forces(args.source)
    panel = protocol.panel(picks, doc, cfg["reference"])
    candidate, prior = panel["selected"], panel["reference"]
    env = drive.environment(args.phase in drive.PHASES)
    body, earlier, comparison = baseline(env, cfg, args.reference)
    library = rule.read(s.e.RESULT, cfg["sources"][str(s.e.RESULT)])
    if earlier["static"] != 6 or earlier["joint_pass"]:
        raise ValueError("Different historical loads")
    specs = {prior: body}
    forces = {prior: library["results"][prior]}
    for name in panel["measure"]:
        if name in env.pairs:
            raise ValueError("Duplicate motion test")
        static = doc if name == candidate else library
        expected = (
            s.formula(picks["jobs"][name]["loss"])
            if name == candidate
            else (6589, 3506, 11425, rule.MASS)
        )
        pair, drawing = assembly(name, static["drawings"][name], expected)
        if any(
            drawing[k] != body[k]
            for k in ("driver", "driver_atoms", "diameters_A", "envelope_A", "box_A")
        ):
            raise ValueError("Different outer geometry or shaft placement")
        env.pairs[name] = pair
        specs[name] = drawing
        forces[name] = static["results"][name]
    env.stamp = dict(
        version=cfg["version"],
        protocol=protocol.PIN,
        source=args.source,
        search=doc["search"],
        reference=args.reference,
        prior=stamp(env.stamp),
        panel=panel,
        drawings=specs,
        runner=digest(Path(__file__)),
        grading=digest(Path(protocol.__file__)),
    )
    return env, panel, forces, earlier, comparison


def assess(source, data):
    env, panel, forces, earlier, comparison = source
    name, prior = panel["selected"], panel["reference"]
    if set(data) != set(panel["measure"]) or prior in data:
        raise ValueError("Extra, missing or repeated measurements")
    totals = {}
    all_pairs = {prior: comparison}
    for k in panel["measure"]:
        marks, pairs = drive.build.measurements(env, k, data[k], drive.audit, encode)
        totals[k] = protocol.summarize(k, forces[k], marks)
        all_pairs[k] = pairs
    top = totals[name]
    if (
        top["static"] != panel["static"]
        or top["mass_mDa"] != panel["mass_mDa"]
        or panel["diagnostic"] != (top["static"] != 8)
        or prior in totals
    ):
        raise ValueError("Changed selection or material")
    against = {}
    for parent in sorted(set(panel["parents"]) | {prior}):
        ctrl = earlier if parent == prior else totals[parent]
        if ctrl["static"] != 6 or ctrl["joint_pass"]:
            raise ValueError("Changed reference panel")
        changes = drive.build.contrast(
            all_pairs[name], top["mass_mDa"], all_pairs[parent], rule.MASS
        )
        against[parent] = dict(
            **changes,
            static_gain=top["static"] - ctrl["static"],
            ancestor=parent in panel["parents"],
        )
    return dict(
        **env.stamp,
        results=totals,
        reference_result=earlier,
        comparisons=against,
        success=top["joint_pass"],
        recorded=64 * len(totals),
        repeated=64 * len(totals),
        reused=64,
        steps=sum(v["steps"] for v in totals.values()),
        payload=stamp(data),
    )


def launch(args, source):
    env, panel, *_ = source
    drive.control(args, env)
    for name in panel["measure"][:: -1 if args.phase == drive.PHASES[1] else 1]:
        drive.run(SimpleNamespace(**vars(args), panel=name), env, {name: rule.MOUNT}, name)


def finish(args, source):
    env, panel, *_ = source
    creating = args.phase == "record"
    raw, out = protocol.RAW, protocol.OUT
    if any(p.is_symlink() or p.exists() == creating for p in [raw, out]):
        raise ValueError("Use a new report or verify both existing files")
    data = (
        drive.store.read(raw, ARCHIVE)
        if args.phase == "check"
        else {
            name: drive.collect(SimpleNamespace(root=args.root, panel=name), env, name)
            for name in panel["measure"]
        }
    )
    summary = assess(source, data)
    if creating:
        drive.f.budget(raw.parent, args.output_reserve_gb, ARCHIVE)
        drive.store.save(raw, data, ARCHIVE)
    if encode(data) != encode(drive.store.read(raw, ARCHIVE)):
        raise ValueError("Drive archive changed")
    receipt = dict(**summary, archive=digest(raw))
    pin = drive.write(out, receipt, creating, args.output_reserve_gb)
    if args.phase == "check" and pin != args.sha256:
        raise ValueError("Supply the published result")
    print(out, pin, receipt["recorded"], receipt["success"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("inputs", *drive.PHASES, "record", "verify", "check"))
    p.add_argument(
        "--source", required=True, help="Published Split Paths signed force report SHA-256"
    )
    p.add_argument("--reference", required=True, help="Evolved panel of Light Drive, SHA-256")
    p.add_argument("--root", type=Path, default=Path("runs/split-drive"))
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument("--sha256")
    args = p.parse_args(argv)
    if (args.phase == "check") != (args.sha256 is not None):
        p.error("Only check takes a drive result digest")
    if args.root.is_symlink():
        p.error("Use a regular trial directory")
    source = setup(args)
    if args.phase == "inputs":
        print(stamp(source[0].stamp), source[1])
    elif args.phase in drive.PHASES:
        launch(args, source)
    else:
        finish(args, source)


if __name__ == "__main__":
    main()
