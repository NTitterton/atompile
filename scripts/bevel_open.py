"""Repeat the initial torque or exchange reverse command sequences at 24.5 ps."""

from __future__ import annotations

import argparse
import fcntl
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pitch_results as previous

from atompile.fetch import digest
from nanollm.bevel import open_loop as policy
from nanollm.gears.tournament import fingerprint, save

pitch = previous.exp
base = pitch.base
ROOT = Path("runs/bevel-open-loop")
COLUMNS = base.launch.COLUMNS


@dataclass(frozen=True)
class Treatment:
    parent: pitch.Branch
    method: str
    donor: str | None = None

    @property
    def name(self):
        return self.parent.source.name + "-" + self.method

    @property
    def start(self):
        return 2 * policy.SWITCH - 1 if self.method == "crossed" else 0

    @property
    def branch(self):
        return self.start + 1 if self.start else 2


def settings():
    spec = policy.settings()
    cfg, initial, prior, branches = pitch.conditions()
    if (
        spec["prior"] != pitch.PIN
        or digest(previous.ARCHIVE) != spec["receipts"]
        or digest(previous.REPORT) != spec["outcomes"]
    ):
        raise ValueError("Use the measured pitch trajectories")
    records = previous.read()
    if (
        records["plan"] != prior
        or fingerprint(records) != base.read(previous.REPORT)["trajectories"]
    ):
        raise ValueError("Unmatched drive records")
    book = records["records"]
    jobs = []
    for p in branches:
        if p.method != "instant":
            continue
        src = p.source
        if (
            src.program != spec["assembly"]
            or src.preparation not in spec["preparation"]
            or src.load not in spec["direction"]
        ):
            raise ValueError("Wrong speed panel")
        jobs.append(Treatment(p, "constant"))
        if src.load < 0:
            (donor,) = [
                other.name
                for other in branches
                if other.method == "instant"
                and other.source.load == src.load
                and other.source.preparation != src.preparation
            ]
            jobs.append(Treatment(p, "crossed", donor))
    commands = {j.name: policy.command_table(book, j.method, j.parent.name, j.donor) for j in jobs}
    if (
        len(commands) != 6
        or sum((j.parent.blocks - j.start) * j.parent.source.count for j in jobs)
        != spec["additional_steps"]
    ):
        raise ValueError("Unequal simulation budget")
    meta = dict(
        protocol=policy.PIN,
        sources={p.name: digest(p) for p in (Path(__file__), Path(policy.__file__))},
        histories=fingerprint(prior),
        commands=fingerprint(commands),
        jobs=[asdict(j) for j in jobs],
    )
    return cfg, initial, meta, jobs, book, commands


def source_path(original, histories, j, k):
    if k <= j.parent.start:
        return base.block_path(original, j.parent.source, k)
    return pitch.path(histories, j.parent, k)


def before(original, histories, j, k, book):
    item = base.get(source_path(original, histories, j, k))
    if item[1] != book[j.parent.name]["frames"][k]["proof"]:
        raise ValueError("Earlier trajectory does not match its public record")
    return item


def transition(info, arrays):
    return {k: v for k, v in info["state"].items() if k != "command"}, arrays


def recover(cfg, initial, meta, original, histories, j, book, table, native):
    src = j.parent.source
    s, start, prev, host = base.start(cfg, original, src, initial, native=native)
    if s.stride != 2 * src.count:
        raise ValueError("The motor interval changed")
    for k in range(j.start + 1):
        info, key, arrays = before(original, histories, j, k, book)
        header = dict(
            plan=initial if k <= j.parent.start else meta["histories"],
            job=asdict(src if k <= j.parent.start else j.parent),
            build=host,
            block=k,
            previous=prev,
        )
        state = pitch.validate(s, src, k, header, info, arrays, start)
        policy.verify_trace(arrays["trace"], COLUMNS, s, table, k, original=True)
        prev = key
    return s, state, prev, host


def run(cfg, initial, meta, j, book, table, a):
    src = j.parent.source
    s, state, prior, host = recover(
        cfg, initial, meta, a.original, a.histories, j, book, table, not a.verify
    )
    plan = fingerprint(meta)
    start = state
    written = 0
    for k in range(j.start + 1, j.parent.blocks + 1):
        path = base.block_path(a.root, j, k)
        header = dict(plan=plan, job=asdict(j), build=host, block=k, previous=prior)
        if not path.exists() and not a.verify:
            if shutil.disk_usage(a.root).free < a.reserve_gb * 1.0e9 + 20_000_000:
                raise ValueError("Insufficient disk reserve")
            trace, err = base.integrate(cfg, s, src, state, k)
            if k % 2 == 0:
                state.command = policy.torque(s, table, k)
                trace[-1] = s.row(state)
            policy.verify_trace(trace, COLUMNS, s, table, k, original=k <= j.branch)
            base.save_state(path, dict(header, reload_error=err), state, trace)
            written += 1
            print(j.name, k, j.parent.blocks, f"{state.step * s.dt:.3f} ps", flush=True)
        info, prior, arrays = base.get(path)
        state = pitch.validate(s, src, k, header, info, arrays, start)
        s.check(state, spinning=True)
        policy.verify_trace(arrays["trace"], COLUMNS, s, table, k, original=k <= j.branch)
        if not a.verify and not np.array_equal(s.row(state), arrays["trace"][-1]):
            raise ValueError("Native reload changed a stored observable")
        if k <= j.branch:
            ref, _, saved = before(a.original, a.histories, j, k, book)
            policy.compare_transition(
                transition(info, arrays), transition(ref, saved), COLUMNS, switch=k == j.branch
            )
        if (a.limit and written >= a.limit) or (a.verify and a.stop == k):
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=base.ROOT)
    p.add_argument("--histories", type=Path, default=pitch.ROOT)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--name")
    p.add_argument("--limit", type=int, help="Write at most this many additional blocks")
    p.add_argument(
        "--stop", type=int, help="Last absolute block to check during partial verification"
    )
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--list", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cfg, initial, meta, jobs, book, commands = settings()
    chosen = [j for j in jobs if not a.name or j.name == a.name]
    if (
        not chosen
        or not 0 <= a.reserve_gb <= 1.0e5
        or a.limit is not None
        and (a.verify or not a.name or not 1 <= a.limit <= 144)
        or a.stop is not None
        and (not a.verify or not a.name or not chosen[0].start < a.stop <= 144)
    ):
        p.error("Invalid trajectory or length")
    if a.list:
        for j in chosen:
            print(
                j.name,
                j.start,
                j.parent.blocks,
                (j.parent.blocks - j.start) * j.parent.source.count,
            )
        print(fingerprint(meta))
        return
    if len({p.resolve() for p in (a.original, a.histories, a.root)}) != 3:
        p.error("Keep the new measurements in a separate folder")
    if a.verify:
        if base.read(a.root / "run.json") != meta:
            raise ValueError("Unexpected open-loop history")
    else:
        a.root.mkdir(parents=True, exist_ok=True)
        with (a.root / ".schedule").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            save(a.root / "run.json", meta)
    for j in chosen:
        if a.verify:
            run(cfg, initial, meta, j, book, commands[j.name], a)
            print("verified", j.name)
        else:
            with base.claim(a.root / j.name) as claimed:
                if not claimed:
                    raise ValueError("Run is already in progress")
                run(cfg, initial, meta, j, book, commands[j.name], a)


if __name__ == "__main__":
    main()
