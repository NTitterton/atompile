"""Complete request 14 past the original five-million-step buffer limit."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import joint_records as rec
import numpy as np
import turn_nominal as nominal

from atompile.fetch import digest
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

study = nominal.study
EXTRA = Path("runs/turn-long")
SOURCE = Path(transfer.__file__).parent
GUARDS = {
    "trajectory.c": (
        "1186b8a9123e591e243b65009d47c4f9982c4789c336c1950ba51268bdb119b1",
        b"n>5000000",
        b"n>8000000",
    ),
    "dynamics.py": (
        "720126fe0347661da42ae84b5ba62f3fc8c81b155115fa33a3ad2cc90b931a81",
        b"n <= 5_000_000",
        b"n <= 8_000_000",
    ),
    "contact.c": ("124e4be6ab5cf603129446544f11a832ac42b1abfdfad67d8174712dc9fbd8b7", None, None),
}
FLAGS = [
    "-O3",
    "-std=c11",
    "-fPIC",
    "-shared",
    "-Wall",
    "-Wextra",
    "trajectory.c",
    "-lm",
    "-o",
    "_trajectory.so",
]
REFERENCE = 0.625
FINE = 0.0390625


def sources():
    files = {}
    for name, (pin, old, new) in GUARDS.items():
        before = (SOURCE / name).read_bytes()
        if hashlib.sha256(before).hexdigest() != pin or (old and before.count(old) != 1):
            raise ValueError("Unexpected integration source")
        files[name] = before if old is None else before.replace(old, new)
    return files


@contextmanager
def extended():
    """Build in isolation. Do not change either of the installed simulators."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for name, data in sources().items():
            (root / name).write_bytes(data)
        subprocess.run([os.environ.get("CC", "cc"), *FLAGS], cwd=root, check=True)
        name = "nanollm.gears._turn_long"
        spec = importlib.util.spec_from_file_location(name, root / "dynamics.py")
        module = importlib.util.module_from_spec(spec)
        if name in sys.modules:
            raise RuntimeError("Extended integrator is already in use")
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            yield module, digest(root / "_trajectory.so")
        finally:
            del sys.modules[name]


def initial(plan, build):
    if digest(study.OUT) != nominal.BASE:
        raise ValueError("Expected the published refinement panel")
    return dict(
        build=build,
        study=plan.source,
        script=digest(Path(nominal.__file__)),
        turns=nominal.BASE,
        settings=[k.token for k, _ in nominal.plan_for(plan).values()],
    )


def original(plan, meta, create):
    jobs = nominal.plan_for(plan)
    key = fingerprint(meta)
    short = [slot for slot in jobs if slot[1] != FINE]
    if len(short) != 6:
        raise ValueError("Changed nominal jobs")

    def one(slot, write):
        setting, brief = jobs[slot]
        return study.rt.record(nominal.ROOT, key, setting, brief, plan.mesh, create=write)

    return rec.collect(nominal.ROOT, meta, short, one, int(create))


def protocol(meta):
    return dict(
        initial=fingerprint(meta),
        script=digest(Path(__file__)),
        files={n: hashlib.sha256(b).hexdigest() for n, b in sources().items()},
        compile=FLAGS,
        steps_limit=8_000_000,
        control_fs=REFERENCE,
        long_fs=FINE,
    )


def sample(engine, mesh, setup):
    trial = engine.drive(
        mesh,
        setup.span,
        setup.axial,
        setup.clock,
        setup.load,
        pitch_ps=setup.pitch,
        scale=setup.scale,
        cold=setup.cold,
        pitches=setup.pitches,
        dt=setup.dt,
        fast=True,
    )
    n = round(setup.pitch / setup.dt)
    if setup.cold or not math.isclose(n * setup.dt, setup.pitch):
        raise ValueError("Expected integer step counts per warm pitch")
    peaks = []
    for first in range(0, len(trial.trace) - 1, n):
        window = trial.trace[first : first + n + 1]
        i = int(np.argmax(window[:, 9]))
        peaks.append(
            dict(
                step=first + i,
                reaction_nn=float(window[i, 9]),
                phase_at_end_teeth=float(window[-1, 4]),
            )
        )
    return dict(measurement=trial.metrics, pitches=peaks)


def schedule(plan):
    # Require both reference calculations before either long calculation.
    for h in (REFERENCE, FINE):
        for code, m in nominal.motions(plan).items():
            setup, brief = plan.jobs[m, h] if h == REFERENCE else nominal.plan_for(plan)[code, h]
            yield code, m, h, setup, brief


def validate(plan, prior, schedule_item, data):
    code, m, h, setup, brief = schedule_item
    measurement, peaks = data["measurement"], data["pitches"]
    study.rt.regrade(measurement, setup, brief, plan.mesh)
    if h == REFERENCE and measurement != prior[m, h]:
        raise ValueError(f"Different result on the overlap for {code}")
    n = round(setup.pitch / setup.dt)
    steps = measurement["steps"]
    if (
        len(peaks) != math.ceil(steps / n)
        or not peaks
        or max(p["reaction_nn"] for p in peaks) != measurement["peak_reaction_nn"]
        or any(
            not (i * n <= p["step"] <= min((i + 1) * n, steps))
            or not 0 <= p["reaction_nn"] < math.inf
            or not math.isfinite(p["phase_at_end_teeth"])
            for i, p in enumerate(peaks)
        )
    ):
        raise ValueError("Peak trace disagrees with aggregate")
    return measurement


def finish(plan, meta, prior):
    with rec.lock(EXTRA / ".run.lock"), extended() as (engine, binary):
        ctx = dict(protocol=protocol(meta), binary=binary)
        rec.ensure(EXTRA / "run.json", ctx, True)
        for item in schedule(plan):
            code, _, h, setup, _ = item
            path = EXTRA / (setup.token + ".json")
            if not path.exists():
                result = sample(engine, plan.mesh, setup)
                validate(plan, prior, item, result)
                rec.ensure(
                    path,
                    dict(context=fingerprint(ctx), data=result, digest=fingerprint(result)),
                    True,
                )
            row = load_measurement(plan, prior, item, ctx)
            print(code, h, row["measurement"]["peak_reaction_nn"], flush=True)


def load_measurement(plan, prior, item, ctx):
    row = rec.load(EXTRA / (item[3].token + ".json"))
    if row["context"] != fingerprint(ctx) or row["digest"] != fingerprint(row["data"]):
        raise ValueError("Different simulator or damaged trace")
    validate(plan, prior, item, row["data"])
    return row["data"]


def report(plan, meta, prior, ctx, short, observed):
    if ctx["protocol"] != protocol(meta) or len(bytes.fromhex(ctx["binary"])) != 32:
        raise ValueError("Unexpected extended build")
    raw = list(short)
    for item, data in zip(schedule(plan), observed, strict=True):
        trial = validate(plan, prior, item, data)
        if item[2] == FINE:
            raw.append(trial)
    if len(short) != 6 or len(raw) != 8:
        raise ValueError("Incomplete set")
    return dict(
        origin=meta,
        extension=ctx,
        short=short,
        checks=observed,
        digest=fingerprint(raw),
        results=nominal.interpret(plan, raw),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=study.DATA)
    cli.add_argument("--out", type=Path, default=nominal.OUT)
    cli.add_argument("command", choices=("initial", "long", "assemble", "verify"))
    args = cli.parse_args()
    plan = study.Plan.load(args.dataset)
    build, prior = study.read(plan)
    meta = initial(plan, build)
    if args.command in ("initial", "long") and transfer.compiled() != build:
        raise ValueError("Run on the original panel host")
    if args.command == "initial":
        original(plan, meta, True)
        return
    if args.command == "long":
        finish(plan, meta, prior)
        return
    if args.command == "assemble":
        short = original(plan, meta, False)
        ctx = rec.load(EXTRA / "run.json")
        trials = [load_measurement(plan, prior, item, ctx) for item in schedule(plan)]
    else:
        saved = rec.load(args.out)
        short, ctx, trials = saved["short"], saved["extension"], saved["checks"]
    rec.ensure(args.out, report(plan, meta, prior, ctx, short, trials), args.command == "assemble")
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
