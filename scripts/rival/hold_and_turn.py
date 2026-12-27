"""Join flexible static load checks to the same installed repairs under rigid motion."""

import argparse
import json
from collections import Counter
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot

STILL = ["driver", "output", "spacing_a", "axial_a", "register", "start_tooth", "torque_pn_nm"]
MOVING = [
    "driver_cut",
    "follower_cut",
    "span_angstrom",
    "axial_angstrom",
    "register",
    "start",
    "load_pn_nm",
]
CASES = {
    "warm_forward": (1, False),
    "warm_reverse": (-1, False),
    "cold_forward": (1, True),
    "cold_reverse": (-1, True),
}


def key(row, columns):
    return tuple(row[c] for c in columns)


def join(static, moving, cfg):
    """Read two trials tables. There are two directions and two starts per direction."""
    requests = {
        f"{i:03}/{player}": f"transfer.{i:03}.{player}"
        for i in range(cfg["sessions"])
        for player in cfg["players"]
    }
    holds = {name: {} for name in requests}
    turns = {name: {} for name in requests.values()}
    seen = set()
    for row in static:
        sign = row["direction"]
        if (
            row["id"] in seen
            or not row["designs"]
            or row["core_a"] != cfg["core_a"]
            or sign not in (-1, 1)
            or not sign * row["torque_pn_nm"] > 0
            or row["passed"] != (row["failed"] == [])
        ):
            raise ValueError("Unexpected static measurement, sign or support")
        seen.add(row["id"])
        for name in row["designs"]:
            if name not in holds or sign in holds[name]:
                raise ValueError("Unknown or duplicate stationary trial")
            holds[name][sign] = row
    for row in moving:
        if row["id"] not in turns:
            continue
        group = turns[row["id"]]
        mode = row["case"]
        if mode in group or mode not in CASES or row["cold_start"] != CASES[mode][1]:
            raise ValueError("Unexpected motion case")
        group[mode] = row

    unique = {}
    installation = {}
    for name, trial in requests.items():
        seats, runs = holds[name], turns[trial]
        if seats.keys() != {-1, 1} or runs.keys() != CASES.keys():
            raise ValueError(f"Missing signed measurement for {name}")
        for mode, (sign, _) in CASES.items():
            if key(seats[sign], STILL) != key(runs[mode], MOVING):
                raise ValueError(f"Geometry or load mismatch for {trial} {mode}")
        if (
            key(seats[1], STILL)[:-1] != key(seats[-1], STILL)[:-1]
            or seats[1]["torque_pn_nm"] != -seats[-1]["torque_pn_nm"]
        ):
            raise ValueError("Different installations for opposite directions")
        i, player = name.split("/")
        for r in runs.values():
            condition = (r["start"], abs(r["load_pn_nm"]), r["pitch_ps"], r["sigma_multiplier"])
            if installation.setdefault(i, condition) != condition:
                raise ValueError("Different tooth, duty or contact scale within a session")
        ids = [seats[s]["id"] for s in (1, -1)]
        item = dict(
            session=int(i),
            static_ids=ids,
            failures=[
                dict(direction=s, checks=seats[s]["failed"])
                for s in (1, -1)
                if not seats[s]["passed"]
            ],
            failed_starts=[mode for mode in CASES if not runs[mode]["admissible"]],
        )
        # Count identical machines once per installation, even when several policies use them.
        identity = (int(i), key(seats[1], STILL))
        cases, players = unique.setdefault(identity, (item, []))
        if cases != item:
            raise ValueError("Shared build has different measurements")
        players.append(player)

    records = [dict(row, players=players) for row, players in unique.values()]
    if len(records) * 2 != len(seen):
        raise ValueError("Unmatched or cross-session use of a signed measurement")
    return records


def summarize(rows):
    rows = list(rows)
    counts = Counter((not r["failures"], not r["failed_starts"]) for r in rows)
    return dict(
        total=sum(counts.values()),
        both=counts[True, True],
        hold_only=counts[True, False],
        turn_only=counts[False, True],
        neither=counts[False, False],
        turn_only_force_tolerance=sum(
            not r["failed_starts"]
            and bool(r["failures"])
            and all(f["checks"] == ["free_force"] for f in r["failures"])
            for r in rows
        ),
    )


def trials(db, split, fields):
    for batch in db.batches("trials", split, columns=fields):
        yield from batch.to_pylist()


def compare(static, repairs, cfg):
    held = trials(
        static, "repair", [*STILL, "id", "designs", "direction", "core_a", "passed", "failed"]
    )
    turns = trials(
        repairs,
        "test",
        [*MOVING, "id", "case", "cold_start", "pitch_ps", "sigma_multiplier", "admissible"],
    )
    rows = join(held, turns, cfg)
    return dict(
        static=static.sha256,
        repairs=repairs.sha256,
        distinct=summarize(rows),
        policies={p: summarize(row for row in rows if p in row["players"]) for p in cfg["players"]},
        records=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--index", type=Path, default=Path("reports/experiments.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/hold-and-turn.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    pins = json.loads(args.index.read_bytes())["snapshots"]
    cfg = json.loads(Path("configs/repair-load.json").read_bytes())
    static, repairs = (
        Snapshot(args.root / name, sha256=pins[name]["sha256"])
        for name in ("static-load", "repairs")
    )
    outcome = compare(static, repairs, cfg)
    if args.verify or args.report.exists():
        if json.loads(args.report.read_bytes()) != outcome:
            raise ValueError("Different joint results")
    else:
        atomic_json(args.report, outcome)
    print(outcome["distinct"])


if __name__ == "__main__":
    main()
