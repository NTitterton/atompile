"""Use only training records to fit and audit all Whole Pattern players."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import pattern_audit as audit

r = audit.run


def main():
    p = ArgumentParser(description=__doc__)
    stage = p.add_mutually_exclusive_group(required=True)
    for cmd in ("fit", "record", "verify"):
        stage.add_argument("--" + cmd, action="store_true")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoints", type=Path, default=r.backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.fit != bool(a.cache):
        p.error("Specify a training cache only with --fit")
    data = r.inputs(a.root, a.teacher, a.checkpoints)
    if a.fit:
        r.train(a.output, data, a.cache, a.checkpoints, guard=a.guard_service, reserve=a.reserve_gb)
        return
    with r.league.lock(a.output, verify=True):
        note = audit.report(a.output, data)
    r.league.ensure(r.FIT, note, verify=a.verify)
    print("Whole Pattern", r.digest(r.FIT), flush=True)


if __name__ == "__main__":
    main()
