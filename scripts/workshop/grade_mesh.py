"""Grade matched stationary responses after independent checks of both shaft moments."""

from argparse import ArgumentParser
from pathlib import Path

if __package__:
    from . import check_mesh as audit
else:
    import check_mesh as audit

data = audit.data


def result(plan, requests, verification):
    if data.digest(data.PROOF) != verification:
        raise ValueError("Need a verified audit")
    receipt, items = audit.read(plan, requests)
    if audit.report(plan, requests, receipt, items) != data.d.read(data.PROOF):
        raise ValueError("State inventory changed")
    return dict(
        version="loaded-mesh-v1",
        plan=plan,
        measurements=requests,
        audit=verification,
        script=data.digest(Path(__file__)),
        scoring=data.digest(Path(audit.score.__file__)),
        **audit.score.grade(data.settings(), items),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--measurements", required=True)
    p.add_argument("--audit", required=True)
    p.add_argument("--out", type=Path, default=data.RESULTS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.record and (a.out.exists() or a.out.is_symlink()):
        p.error("Choose a new results file")
    doc = result(a.plan, a.measurements, a.audit)
    data.scan.write_once(a.out, data.encode(doc), a.verify)
    print("graded", data.digest(a.out))


if __name__ == "__main__":
    main()
