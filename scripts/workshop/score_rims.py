"""Score eight answer batches against the public roster. Simulate missing wheels only."""

import argparse
from pathlib import Path

from nanollm.workshop import submitted_rims as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("submit", "plan", *run.PHASES, "record", "verify", "check"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--files", nargs=8, type=Path, help="Eight answer files, in order")
    p.add_argument("--simultaneous", action="store_true")
    p.add_argument("--entry", help="SHA-256 printed by submit")
    p.add_argument("--reference", help="SHA-256 of reports/eight-fields.json")
    p.add_argument("--sha256", help="SHA-256 printed by record")
    p.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    a = p.parse_args()
    if (a.phase == "check") != (a.sha256 is not None) or a.limit and a.phase not in run.PHASES:
        p.error("Use --sha256 with check. Only a measurement phase accepts --limit.")
    if a.phase == "submit":
        if not a.files or a.entry or a.reference:
            p.error("Use the eight --files, without scores or receipts")
        return run.submit(a.root, a.files, a.simultaneous, a.reserve_gb)
    if a.files or a.simultaneous or not a.entry or not a.reference:
        p.error("Read back the submission using --entry and --reference")
    prepared = run.prepare(a.root, a.entry, a.reference)
    if a.phase == "plan":
        print(prepared[0])
    elif a.phase in run.PHASES:
        run.measure(a.root, a.phase, prepared, a.fields, a.workers, a.limit, a.reserve_gb)
    else:
        run.collect(a.root, a.phase, prepared, a.reserve_gb, a.sha256)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError) as exc:
        raise SystemExit(str(exc)) from exc
