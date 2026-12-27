"""Summarize the static load results after every independent force replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import seat

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import loading as exp
from nanollm.rival import seat_results as stats

REPORT = Path("reports/static-load.json")


def verify_records(plan, proof, rows):
    if proof["schedule"] != fingerprint(plan) or proof["records"] != [fingerprint(r) for r in rows]:
        raise ValueError("Different static load observations")
    for row, check in zip(rows, proof["checks"], strict=True):
        done = row["receipt"]["result"]["status"] == "measured"
        if (
            done != (check is not None)
            or done
            and not (
                0 <= check["energy_ev"] < 1.0e-5
                and 0 <= check["force_ev_a"] < 1.0e-5
                and 0 <= check["moment_pn_nm"] < 1.0e-3
            )
        ):
            raise ValueError("Missing or failed replay")
        if row["build"] != proof["origins"][fingerprint(row["build"])]:
            raise ValueError("Unrecorded measurement host")


def summary(plan, proof, rows):
    verify_records(plan, proof, rows)
    obs = [r["receipt"]["result"] for r in rows]
    result = stats.analysis(plan["study"], obs)
    checks = [r for r in proof["checks"] if r]
    return dict(
        schedule=fingerprint(plan),
        replay=fingerprint(proof),
        code={p.name: digest(p) for p in (Path(__file__), Path(stats.__file__))},
        max_replay_error={k: max(r[k] for r in checks) for k in checks[0]} if checks else {},
        vectors=2
        * sum(
            r["receipt"]["initial"]["sites"]
            for r in rows
            if r["receipt"]["result"]["status"] == "measured"
        ),
        **result,
    )


def observations(root, plan):
    for i, key, args in seat.tasks(plan):
        row, _, _ = seat.collect(root / f"trial-{i:04}", key, args)
        if i % 20 == 19:
            print(i + 1, "checked", flush=True)
        yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--root", type=Path, default=exp.DATA)
    cli.add_argument("--replay", type=Path, default=seat.AUDIT)
    cli.add_argument("--report", type=Path, default=REPORT)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    plan = seat.prepared(args.sha256)
    proof = seat.read(args.replay)
    result = summary(plan, proof, list(observations(args.root, plan)))
    if args.verify:
        if seat.read(args.report) != result:
            raise ValueError("Different comparison")
    else:
        save(args.report, result)
    print(args.report, digest(args.report), result["unique"])


if __name__ == "__main__":
    main()
