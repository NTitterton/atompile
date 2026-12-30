"""Replay frozen chain choices against the complete Open Exchange observations."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from atompile import single_results as s
from atompile.fetch import digest
from nanollm.workshop import single_players as players

if __package__:
    from . import two_orders as pooled
else:
    import two_orders as pooled

old, api = pooled.old, s.api
SUMMARY = Path("reports/single-chains.json")
SUBSET = Path("reports/single-chains.json.gz")
LIMIT = 8_000_000


def report(pin, reference):
    decisions, _, cases, attacks = players.locked(pin)
    cfg = players.enc.settings()["pins"]
    if (
        old.REPORT.is_symlink()
        or digest(old.REPORT) != reference
        or digest(pooled.PICKS) != cfg[str(pooled.PICKS)]
        or cfg[str(old.j.DECISIONS)] != pooled.CHOICES
    ):
        raise ValueError("Need the original study and the two earlier submissions")
    observations = old.archived()
    parent = json.loads(old.REPORT.read_bytes())
    if (
        parent["choices"] != pooled.CHOICES
        or parent["raw"] != hashlib.sha256(observations).hexdigest()
        or parent["inventory"] != decisions["inventory"]
        or parent["program"] != digest(Path(old.__file__))
        or parent["scoring"] != digest(Path(s.old.__file__))
        or parent["observations"] != digest(old.j.REPORTS["test"])
    ):
        raise ValueError("Mismatched published response records")
    grades = old.load(observations, cases)
    prior, raw, parents, _ = old.players.locked(pooled.CHOICES)
    if parents != cases:
        raise ValueError("Different physical questions")
    combined = json.loads(pooled.PICKS.read_bytes())
    options = pooled.q.proposals([r for _, r in cases], prior["answers"], raw)
    if combined["source"] != pooled.CHOICES or any(combined[k] != v for k, v in options.items()):
        raise ValueError("Inconsistent combined proposals")
    comparison, details = s.grade(cases, grades, decisions, prior, combined, attacks)
    if [comparison[k] for k in ("drawings", "trades", "unresolved")] != [
        parent[k] for k in ("available", "trades", "unresolved")
    ]:
        raise ValueError("Different evaluation coverage")
    body = api.canonical(details)
    summary = dict(
        version="single-grades-1",
        protocol=players.task.RULES,
        choices=pin,
        exchange=reference,
        raw=parent["raw"],
        subset=hashlib.sha256(body).hexdigest(),
        combined=cfg[str(pooled.PICKS)],
        program=digest(Path(__file__)),
        comparison=digest(Path(s.__file__)),
        **comparison,
    )
    return summary, body


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("record", "verify"))
    p.add_argument("--choices", required=True)
    p.add_argument("--exchange", required=True)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    verify = a.stage == "verify"
    if any(path.is_symlink() for path in (SUMMARY, SUBSET)) or SUMMARY.exists() != verify:
        p.error("Expected a new or published result")
    summary, raw = report(a.choices, a.exchange)
    if len(raw) > LIMIT:
        raise ValueError("Large row subset")
    if not verify:
        old.g.BUDGET(SUMMARY.parent, a.reserve_gb, LIMIT + 5_000_000)
        if not SUBSET.exists():
            old.g.atomic(SUBSET, gzip.compress(raw, compresslevel=6, mtime=0))
    if SUBSET.stat().st_size > LIMIT:
        raise ValueError("Large grade archive")
    with gzip.open(SUBSET, "rb") as handle:
        if handle.read(LIMIT + 1) != raw:
            raise ValueError("Published per-parent grades changed")
    players.league.ensure(SUMMARY, summary, verify=verify)
    print(
        a.stage,
        digest(SUMMARY),
        summary["primary"]["mean"],
        summary["primary"]["pass_change"],
        flush=True,
    )


if __name__ == "__main__":
    main()
