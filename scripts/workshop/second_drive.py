"""Compare the second split with its own parent under identical drive conditions."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from atompile import second_drive as protocol
from atompile.fetch import digest

if __package__:
    from . import light_drive as drive
    from . import second_loads as signed
    from . import split_drive as prior
else:
    import light_drive as drive
    import second_loads as signed
    import split_drive as prior

rule, s = protocol.light, protocol.s
encode, stamp = drive.encode, drive.fingerprint
ARCHIVE = drive.ARCHIVE
assembly = prior.assembly


def verify_forces(pin):
    doc = rule.read(s.RESULT, pin)
    picks = protocol.force.panel(doc["plan"], doc["picks"])
    info, _ = signed.geometry(picks)
    raw = signed.op.archive(signed.RAW, None, False)
    expected = dict(
        **signed.identity(picks),
        raw=digest(signed.RAW),
        **signed.evaluate(picks, info, raw, doc["picks"]),
    )
    if signed.encode(expected) != s.RESULT.read_bytes():
        raise ValueError("Static panel did not reproduce")
    return doc, picks


def baseline(simulate, cfg, pin):
    """Recompute the original motion receipt from its separate published archive."""
    original = protocol.prior
    if pin != cfg["sources"][str(original.OUT)]:
        raise ValueError("Need the exact parent drive report")
    doc = rule.read(original.OUT, pin)
    expected_source = cfg["sources"][str(s.s.RESULT)]
    if doc["source"] != expected_source or doc["panel"]["selected"] != s.START:
        raise ValueError("Changed parent measurements")
    args = SimpleNamespace(
        source=expected_source, reference=doc["reference"], phase="measure" if simulate else "check"
    )
    source = prior.setup(args)
    env = source[0]
    data = drive.store.read(original.RAW, prior.ARCHIVE)
    report = prior.assess(source, data)
    if encode(dict(**report, archive=digest(original.RAW))) != encode(doc):
        raise ValueError("Changed parent drive or mount")
    earlier = doc["results"][s.START]
    marks, comparison = drive.build.measurements(env, s.START, data[s.START], drive.audit, encode)
    if (
        earlier["static"] != 8
        or earlier["mass_mDa"] != protocol.MASS
        or earlier["joint_pass"] is not True
        or earlier["motion"]["passing"] != 32
        or len(marks) != 64
        or len(comparison) != 32
    ):
        raise ValueError("Unexpected parent grade")
    return env, env.stamp["drawings"][s.START], earlier, comparison


def setup(args):
    cfg = protocol.settings()
    doc, picks = verify_forces(args.source)
    panel = protocol.panel(picks, doc, s.START)
    name = panel["selected"]
    env, body, earlier, comparison = baseline(args.phase in drive.PHASES, cfg, args.reference)
    if name in env.pairs or panel["measure"] != [name]:
        raise ValueError("Duplicate or extra motion test")
    pair, drawing = assembly(name, doc["drawings"][name], s.formula(picks["jobs"][name]["loss"]))
    if any(
        drawing[k] != body[k]
        for k in ("driver", "driver_atoms", "diameters_A", "envelope_A", "box_A")
    ):
        raise ValueError("Different outer geometry or shaft placement")
    env.pairs[name] = pair
    env.stamp = dict(
        version="second-drive-1",
        protocol=protocol.PIN,
        source=args.source,
        search=doc["search"],
        picks=doc["picks"],
        reference=args.reference,
        prior=stamp(env.stamp),
        panel=panel,
        drawings={s.START: body, name: drawing},
        runner=digest(Path(__file__)),
        grading=digest(Path(protocol.__file__)),
    )
    return env, panel, doc["results"], earlier, comparison


def assess(source, data):
    env, panel, forces, earlier, comparison = source
    name = panel["selected"]
    if set(data) != {name} or panel["reference"] != s.START or s.START in data:
        raise ValueError("Extra, missing or repeated measurement")
    marks, pairs = drive.build.measurements(env, name, data[name], drive.audit, encode)
    top = protocol.summarize(name, forces[name], marks)
    if (
        top["static"] != panel["static"]
        or top["mass_mDa"] != panel["mass_mDa"]
        or panel["diagnostic"] != (top["static"] != 8)
    ):
        raise ValueError("Changed static selection")
    changes = drive.build.contrast(pairs, top["mass_mDa"], comparison, protocol.MASS)
    return dict(
        **env.stamp,
        results={name: top},
        reference_result=earlier,
        comparison=dict(**changes, static_gain=top["static"] - earlier["static"]),
        success=top["joint_pass"],
        recorded=64,
        repeated=64,
        reused=64,
        steps=top["steps"],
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
        "--source", required=True, help="Published Second Split signed force report SHA-256"
    )
    p.add_argument("--reference", required=True, help="Parent in Split Drive, SHA-256")
    p.add_argument("--root", type=Path, default=Path("runs/second-drive"))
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
