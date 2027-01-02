"""Drive the one qualifying exchange after replaying its complete static comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from atompile import remaining_drive as protocol
from atompile.fetch import digest

if __package__:
    from . import refill_drive as earlier
    from . import remaining_exchanges as trial
else:
    import refill_drive as earlier
    import remaining_exchanges as trial

drive, ARCHIVE, stamp = earlier.drive, earlier.ARCHIVE, earlier.stamp
rule, encode = protocol.study, earlier.encode


def verify_forces(pin):
    doc = rule.s.read(rule.RESULT, pin, rule.SIZE)
    plan, previous, old = rule.prepare()
    rule.checked(plan, doc["plan"])
    panel = protocol.panel(plan, doc)
    source = trial.identity(plan, previous, doc["plan"])
    info, _ = trial.geometry(plan, previous)
    raw = trial.archive(rule.RAW, None, False)
    result = trial.evaluate(plan, previous, old, info, raw, doc["plan"])
    rebuilt = dict(**source, raw=digest(rule.RAW), **result)
    if rule.encode(rebuilt) != rule.RESULT.read_bytes():
        raise ValueError("Static results or controls changed")
    return panel, doc


def setup(args):
    cfg = protocol.settings()
    panel, doc = verify_forces(args.source)
    name = panel["selected"]
    env, body, prior, comparison = earlier.baseline(args.phase in drive.PHASES, cfg, args.reference)
    pair, drawing = earlier.assembly(
        name, doc["drawings"][name], protocol.s.formula(panel["group"])
    )
    if (
        name in env.pairs
        or any(
            drawing[k] != body[k]
            for k in ("driver", "driver_atoms", "diameters_A", "envelope_A", "box_A")
        )
        or drawing["carbon_sha256"] != panel["carbon_sha256"]
    ):
        raise ValueError("Changed fixture or candidate")
    env.pairs[name] = pair
    env.stamp = dict(
        version="remaining-drive-1",
        protocol=rule.PIN,
        source=args.source,
        plan=doc["plan"],
        reference=args.reference,
        prior=stamp(env.stamp),
        panel=panel,
        drawings={protocol.REFERENCE: body, name: drawing},
        runner=digest(Path(__file__)),
        grading=digest(Path(protocol.__file__)),
        motion=digest(Path(earlier.__file__)),
        fixture=digest(Path(protocol.fixture.__file__)),
    )
    return env, panel, doc["results"], prior, comparison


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
    summary = earlier.assess(source, data)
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
        "--source", required=True, help="Published Remaining Exchanges force report SHA-256"
    )
    p.add_argument("--reference", required=True, help="Parent in Split Drive, SHA-256")
    p.add_argument("--root", type=Path, default=Path("runs/remaining-drive"))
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
        earlier.launch(args, source)
    else:
        finish(args, source)


if __name__ == "__main__":
    main()
