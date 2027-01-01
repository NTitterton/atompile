"""Compare long drives with the exact short-launch command ledgers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from atompile.fetch import digest

if __package__:
    from . import drive_prefixes as short
else:
    import drive_prefixes as short

base = short.run
start, f, op = base.start, base.f, base.op
store, encode, fingerprint = base.store, base.encode, base.fingerprint
OUTPUTS, PHASES, ARCHIVE = base.OUTPUTS, base.PHASES, base.ARCHIVE
PREFIX_SHA256 = "8e260ff1f3e53f97b1b74c38f83b549ad839e06c6dfa5bf2b845e6f1e8bfd6b6"
CACHE = "0537afae0d36a12b86edbaa6f03b9b6814150decc0d0ccf221d039d165d5d837"
ROUNDING = {"net_work_ev", "energy_error_ev", "energy_error_fraction"}


def rebuild(key, original, entry):
    """Allow only the exact result obtained from the same motion in both directions of replay."""
    changes = entry["changes"]
    if not isinstance(changes, dict) or not set(changes) <= ROUNDING:
        raise ValueError("Changed more than signed work and its residual")
    if any(not isinstance(v, list) or len(v) != 2 for v in changes.values()):
        raise ValueError("Expected two readings per difference")
    result = dict(original["result"], **{name: pair[1] for name, pair in changes.items()})
    current = dict(original, result=result)
    if encode(short.entry(key, original, current)) != encode(entry):
        raise ValueError("Different constant or per-step ledger")
    # Constant torque uses (K + final contact) - initial contact.
    # The step ledger sums kinetic terms and the contact difference.
    for item, change in [
        (original["result"], original["result"]["delta_energy_ev"]),
        (
            result,
            math.fsum(
                result[k] for k in ("delta_driver_ev", "delta_follower_ev", "delta_contact_ev")
            ),
        ),
    ]:
        net = item["net_work_ev"]
        residual = net - item["load_work_ev"] - change
        scale = max(1e-8, item["positive_work_ev"], item["load_work_ev"], abs(change))
        if (
            item["energy_error_ev"] != residual
            or item["energy_error_fraction"] != abs(residual) / scale
        ):
            raise ValueError("Different work balance or residual")
    return current


def checked(env, pin):
    """Keep the original environment intact for calibration and controls."""
    path = short.OUT
    if pin != short.CALIBRATION or path.is_symlink() or digest(path) != PREFIX_SHA256:
        raise ValueError("Changed mounting choice or missing paired control proof")
    doc = json.loads(path.read_bytes())
    rows = doc.pop("starts")
    if encode(doc) != encode(short.header(env)) or doc["run"] != CACHE:
        raise ValueError("Different solver or historical controls")
    steps = dict(env.previous["step"])
    for key, record in zip(short.KEYS, rows, strict=True):
        steps[key] = rebuild(key, steps[key], record)
    verified = SimpleNamespace(**dict(vars(env), previous=dict(env.previous, step=steps)))
    if fingerprint(base.header(verified, "confirm", pin)) != CACHE:
        raise ValueError("Changed raw trajectory identity")
    return verified


def header(env, stage, pin):
    raw = base.header(env, stage, pin)
    if fingerprint(raw) != CACHE or pin != short.CALIBRATION:
        raise ValueError("Use the measured controls and the published choices")
    return dict(
        **raw,
        raw_run=CACHE,
        prefix_proof=PREFIX_SHA256,
        prefix_replay=digest(Path(short.__file__)),
        prefix_verifier=digest(Path(__file__)),
    )


def evaluate(env, stage, selection, payload, prior):
    verified = checked(env, short.CALIBRATION)
    return base.evaluate(verified, stage, selection, payload, prior)


def report(args, env, selection, prior):
    path = OUTPUTS[args.stage]
    archive = path.with_suffix(".json.gz")
    create = args.phase == "record"
    payload = (
        store.read(archive, ARCHIVE)
        if args.phase == "check"
        else base.collect(args, env, selection)
    )
    grades = evaluate(env, args.stage, selection, payload, prior)
    doc = header(env, args.stage, args.choice)
    if create:
        f.budget(path.parent, args.output_reserve_gb, ARCHIVE)
        store.save(archive, payload, ARCHIVE)
    if encode(store.read(archive, ARCHIVE)) != encode(payload):
        raise ValueError("Changed release or dynamics")
    result = dict(**doc, **grades, archive=digest(archive), payload=fingerprint(payload))
    op.write_once(path, encode(result), not create)
    print(args.stage, digest(path), grades["attempts"], grades["steps"], grades["selection"])

    print(grades["decision"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=(*PHASES, "record", "verify", "check"))
    p.add_argument("--root", type=Path)
    p.add_argument("--choice", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    args.stage = "confirm"
    if args.phase != "check" and args.root is None:
        p.error("Provide the run directory with the original controls")
    out = OUTPUTS["confirm"]
    if any(
        q.is_symlink() or args.phase == "record" and q.exists()
        for q in (out, out.with_suffix(".json.gz"))
    ):
        p.error("Use fresh regular outputs")
    env = start.prepare(args.phase in PHASES)
    if args.phase in PHASES:
        start.controls(args, env)
    selection, prior = start.locked(env, args.choice)
    if args.phase in PHASES:
        base.run(args, checked(env, args.choice), selection)
    else:
        report(args, env, selection, prior)


if __name__ == "__main__":
    main()
