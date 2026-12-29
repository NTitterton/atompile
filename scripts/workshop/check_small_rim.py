"""Recover every rim reaction and check independent force and energy readings."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import check_compliance as base
    from . import small_rim_cycles as experiment
else:
    import check_compliance as base
    import small_rim_cycles as experiment

d, c = experiment.d, experiment.rig


def checked(args):
    cfg, header = experiment.headers(args.plan, args.library)
    if d.CYCLES.is_symlink() or d.digest(d.CYCLES) != args.cycles:
        raise ValueError("Use the repeated cycles")
    data = experiment.read(d.TRACES)
    note = experiment.report(cfg, header, data)
    if d.c.encode(note) != d.c.encode(d.read(d.CYCLES)):
        raise ValueError("Mismatched static results")
    return note, data


def frames(args, engine, uid, desc, part, readings):
    folder = args.root / uid
    if d.f.signature(part) != desc["follower"]:
        raise ValueError("Unexpected part")
    item = dict(atomic_numbers=part.atoms.numbers, positions_angstrom=part.atoms.xyz)
    files = [c.state_file(folder, desc["key"], i) for i in range(len(readings))]
    if folder.is_symlink() or not folder.is_dir() or set(folder.iterdir()) != set(files):
        raise ValueError("Unexpected states")
    first = previous = last = None
    readings_out = []
    for path, row in zip(files, readings, strict=True):
        n = len(part.atoms)
        if path.is_symlink() or path.stat().st_size != 48 * n:
            raise ValueError("Unexpected state size")
        yf = base.state.array(n, path.read_bytes(), row["state_sha256"])
        data = base.state.compare(item, row, yf, first, previous)
        observed = base.check_endpoint(engine, args.library, part, row, yf)
        drop = base.budget(last, row) if last is not None else None
        diameter = float(np.linalg.norm(yf[:, :2], axis=1).max()) * 2
        base.state.close(diameter, 2 * part.radius, 1e-8)
        readings_out.append(
            dict(
                index=row["index"], potential_drop_eV=drop, diameter_A=diameter, **data, **observed
            )
        )
        previous = yf[:, :3]
        last = row
        if first is None:
            first = previous
    return readings_out


def report(note, trials, doc, cycles):
    if set(doc) != set(note["drawings"]) or set(doc) != set(trials):
        raise ValueError("Incomplete state checks")
    points = []
    for uid, measurements in doc.items():
        desc = note["drawings"][uid]
        readings = trials[uid]["readings"]
        for i, (frame, row) in enumerate(zip(measurements, readings, strict=True)):
            if (
                frame["index"] != i
                or row["index"] != i
                or frame["sites"] != desc["atoms"]
                or sum(frame[k] for k in ("hub", "rim", "free")) != frame["sites"]
                or frame["applied_pN_nm"] != row["load_pN_nm"]
                or any(not 0 <= frame[k] <= 2e-6 for k in ("energy_error_eV", "force_error_eV_A"))
            ):
                raise ValueError("Invalid state inventory or force check")
            close = base.state.close
            close(frame["diameter_A"], d.settings()["diameter_A"], 1e-8)
            close(frame["holding_pN_nm"], row["holding_pN_nm"], 1e-7)
            close(frame["hub_pN_nm"], row["hub_pN_nm"], 1e-7)
            close(frame["angle_mdeg"], row["angle_mdeg"], 1e-9)
            wide, narrow = frame["difference_pN_nm"]
            estimate = (4 * narrow - wide) / 3
            close(frame["extrapolated_pN_nm"], estimate)
            close(frame["absolute_error_pN_nm"], abs(row["holding_pN_nm"] - estimate))
            if i:
                close(frame["potential_drop_eV"], base.budget(readings[i - 1], row))
            elif frame["potential_drop_eV"] is not None:
                raise ValueError("Unexpected starting energy difference")
            points.append(frame)
    if len(points) != note["points"]:
        raise ValueError("Different state count")

    def highest(key):
        return max((q[key] for q in points), default=None)

    return dict(
        version="small-rim-audit-v1",
        protocol=d.PIN,
        plan=note["plan"],
        cycles=cycles,
        checker=d.digest(Path(__file__)),
        physics=d.digest(Path(base.__file__)),
        state=d.digest(Path(base.state.__file__)),
        points=len(points),
        atom_records=sum(q["sites"] for q in points),
        maximum_fd_error_pN_nm=highest("absolute_error_pN_nm"),
        maximum_energy_error_eV=highest("energy_error_eV"),
        maximum_force_error_eV_A=highest("force_error_eV_A"),
        drawings=doc,
    )


def run(args):
    note, trials = checked(args)
    if (
        args.root.is_symlink()
        or not args.root.is_dir()
        or set(p.name for p in args.root.iterdir()) != set(note["drawings"])
        or args.out.is_symlink()
        or args.out.exists() != args.verify
    ):
        raise ValueError("Different set of drawing files or previous output")
    engine = c.Simulator.local()
    rigs, _ = d.fleet()
    measured = {}
    for uid, desc in note["drawings"].items():
        part = rigs[uid]["fixed"].machine.follower
        measured[uid] = frames(args, engine, uid, desc, part, trials[uid]["readings"])
        print("audited", len(measured), "of", len(trials), flush=True)
    result = report(note, trials, measured, args.cycles)
    c.save(args.out, (json.dumps(result, allow_nan=False, indent=2) + "\n").encode())
    print("audit", d.digest(args.out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    experiment.common(p)
    p.add_argument("--cycles", required=True)
    p.add_argument("--out", type=Path, default=d.AUDIT)
    run(p.parse_args())


if __name__ == "__main__":
    main()
