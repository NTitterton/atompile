"""Check every available Regrow torque and all finished-order positions and forces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import check_compliance as base
    from . import regrow_response as experiment
else:
    import check_compliance as base
    import regrow_response as experiment

r = experiment.r
c = experiment.rig


def approved(args):
    cfg, game, header = experiment.conditions(args.choices, args.replay)
    if r.LOADED.is_symlink() or c.digest(r.LOADED) != args.loads:
        raise ValueError("Expected measured Regrow cycles")
    data = r.read(r.LOADED)
    check = experiment.summary(cfg, header, data["trials"])
    if r.c.encode(check) != r.c.encode(data):
        raise ValueError("Different load measurements")
    return game, data


def record(args, results, items):
    frames = [x for group in items.values() for x in group]
    if list(items) != list(results["drawings"]):
        raise ValueError("Different drawings or order")
    for uid, group in items.items():
        site = results["drawings"][uid]
        for i, (frame, row) in enumerate(
            zip(group, results["trials"][uid]["readings"], strict=True)
        ):
            if (
                frame["index"] != i
                or frame["sites"] != site["atoms"]
                or frame["applied_pN_nm"] != row["load_pN_nm"]
                or frame["sites"] != sum(frame[k] for k in ("hub", "rim", "free"))
            ):
                raise ValueError("Wrong site inventory or endpoint")
            close = base.state.close
            close(frame["holding_pN_nm"], row["holding_pN_nm"], 1e-7)
            close(frame["angle_mdeg"], row["angle_mdeg"], 1e-9)
            close(frame["hub_pN_nm"], row["hub_pN_nm"], 1e-7)
            wide, narrow = frame["difference_pN_nm"]
            fd = (4 * narrow - wide) / 3
            close(frame["extrapolated_pN_nm"], fd)
            close(frame["absolute_error_pN_nm"], abs(row["holding_pN_nm"] - fd))
            if i == 0:
                if frame["potential_drop_eV"] is not None:
                    raise ValueError("Unexpected earlier load")
            else:
                close(
                    frame["potential_drop_eV"],
                    base.budget(results["trials"][uid]["readings"][i - 1], row),
                )
            for label in ("force_error_eV_A", "energy_error_eV"):
                if not 0 <= frame[label] <= 2e-6:
                    raise ValueError("Different recomputed forces")

    def largest(name):
        return max((x[name] for x in frames), default=None)

    return dict(
        version="regrow-audit-v1",
        choices=args.choices,
        replay=args.replay,
        observations=args.loads,
        checker=c.digest(Path(__file__)),
        physics=c.digest(Path(base.__file__)),
        state=c.digest(Path(base.state.__file__)),
        points=len(frames),
        atom_records=sum(x["sites"] for x in frames),
        maximum_fd_error_pN_nm=largest("absolute_error_pN_nm"),
        maximum_energy_error_eV=largest("energy_error_eV"),
        maximum_force_error_eV_A=largest("force_error_eV_A"),
        drawings=items,
    )


def run(args):
    game, loads = approved(args)
    if c.digest(args.library) != loads["solver"]["library"]:
        raise ValueError("Changed library")
    if (
        args.root.is_symlink()
        or not args.root.is_dir()
        or {f.name for f in args.root.iterdir()} != set(loads["drawings"])
    ):
        raise ValueError("Unexpected drawing directory")
    sim = c.Simulator.local()
    items = {}
    for uid, description in loads["drawings"].items():
        folder = args.root / uid
        rows = loads["trials"][uid]["readings"]
        part = experiment.part(game["finalists"][uid]["body"])
        item = dict(atomic_numbers=part.atoms.numbers, positions_angstrom=part.atoms.xyz)
        files = [c.state_file(folder, description["key"], i) for i in range(len(rows))]
        if folder.is_symlink() or not folder.is_dir() or set(folder.iterdir()) != set(files):
            raise ValueError("Unexpected state inventory")
        first = previous = last = None
        frames = []
        for row, path in zip(rows, files, strict=True):
            n = len(part.atoms)
            if path.is_symlink() or path.stat().st_size != 48 * n:
                raise ValueError("Unexpected state")
            yf = base.state.array(n, path.read_bytes(), row["state_sha256"])
            read = base.state.compare(item, row, yf, first, previous)
            forces = base.check_endpoint(sim, args.library, part, row, yf)
            drop = None if last is None else base.budget(last, row)
            frames.append(dict(index=row["index"], potential_drop_eV=drop, **read, **forces))
            previous = yf[:, :3]
            last = row
            if first is None:
                first = previous
        items[uid] = frames
        print("audited", len(items), "of", len(loads["drawings"]), flush=True)
    return record(args, loads, items)


def save(args, data):
    if args.out.is_symlink() or args.record == args.out.exists():
        raise ValueError("Use a fresh report or verify the existing one")
    c.save(args.out, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(args.out, c.digest(args.out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    experiment.identities(parser)
    parser.add_argument("--loads", required=True)
    parser.add_argument("--library", type=Path, default=c.stationary.SHARED)
    parser.add_argument("--root", type=Path, default=experiment.FOLDER)
    parser.add_argument("--out", type=Path, default=r.AUDIT)
    args = parser.parse_args()
    save(args, run(args))


if __name__ == "__main__":
    main()
