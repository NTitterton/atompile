"""Compare launches only after checking stationary predictions and motion repeats."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import tooth_motion as m


def evaluate(scan, motion):
    if m.digest(m.REPORT) != motion or m.digest(m.q.REPORT) != scan:
        raise ValueError("Different static or dynamic set")
    plan, rows = m.archive("check", None, None)
    checked = m.q.verify(plan, m.q.REPORT, m.q.RAW)
    measured = m.scoring.report(plan, m.f.settings(), rows)
    return dict(
        version="mixed-results-1",
        choices=m.q.PICK,
        motion_report=motion,
        stationary_report=scan,
        script=m.digest(Path(__file__)),
        code=m.digest(Path(m.scoring.__file__)),
        static_differences={
            k: len(v["differences"])
            for k, v in checked["per_drawing"].items()
            if v["differences"] is not None
        },
        static_comparison=checked["comparison"],
        **measured,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stationary", required=True)
    p.add_argument("--motion", required=True)
    p.add_argument("--summary", type=Path, default=m.RESULTS)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = evaluate(a.stationary, a.motion)
    if a.record:
        with a.summary.open("xb") as f:
            f.write(m.c.encode(doc))
    if a.summary.is_symlink() or m.c.encode(doc) != a.summary.read_bytes():
        raise ValueError("Different comparison")
    print("checked", m.digest(a.summary))


if __name__ == "__main__":
    main()
