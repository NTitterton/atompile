"""Grade the sealed protected-start trial. Only fixed choices enter the comparisons."""

from __future__ import annotations

import argparse
import gzip

from atompile import protected_results as grade
from nanollm.workshop import protected_players as play

p = grade.p


def record(args):
    verify = args.mode == "verify"
    out = p.REPORT
    if any(f.is_symlink() or f.exists() != verify for f in (out, grade.TAPE)):
        raise ValueError("Record a fresh grade or verify the full report")
    play.pin(p.ALTS, args.alternatives)
    panel, initial, ballot = play.checked(args.plan, args.observed, args.fit, args.picks)
    same, note, rows = play.trials.archive("alternatives", args.plan, args.picks, "check")
    if same != panel or note["measurements"] != p.N * p.g.ACTIONS * p.s.N:
        raise ValueError("Different drawing set or incomplete measurements")
    report, details = grade.grade(panel, initial, rows, ballot)
    raw = play.s.encode(details)
    if len(raw) > grade.LIMIT:
        raise ValueError("Oversized protected repair labels")
    if not verify:
        play.cache.budget(out.parent, args.reserve_gb, 2 * grade.LIMIT)
        play.s.src.write_once(grade.TAPE, gzip.compress(raw, mtime=0), False)
    if play.s.raw(grade.TAPE, grade.LIMIT) != details:
        raise ValueError("Different action labels")
    doc = dict(
        version="protected-starts-1",
        study=p.PIN,
        plan=args.plan,
        observed=args.observed,
        fit=args.fit,
        picks=args.picks,
        alternatives_report=args.alternatives,
        training=ballot["training"],
        archive=play.pin(grade.TAPE),
        **report,
    )
    play.s.src.write_once(out, play.s.encode(doc), verify)
    print(out, play.pin(out), doc["primary"], flush=True)
    print({k: v["wins"] for k, v in report["methods"]["observed"].items()}, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "verify"))
    for key in ("plan", "observed", "fit", "picks", "alternatives"):
        cli.add_argument("--" + key, required=True)
    cli.add_argument("--reserve-gb", type=float, default=8)
    record(cli.parse_args())


if __name__ == "__main__":
    main()
