"""Prove the minimum peak for one, two and three simultaneous tooth changes."""

import argparse
from fractions import Fraction
from pathlib import Path

from atompile import tooth_path as task
from atompile.fetch import digest
from nanollm.workshop import angle_search as source

CURVE = Path("reports/direction-changes.json")
PIN = "24d31816798ffb5a814c650ba00a383301838cbd0ee2faa449147832554590cc"
REPORT = Path("reports/tooth-path.json")


def inputs():
    record = source.s.verify_file(CURVE, PIN)
    library = record["library"]
    if record["software"][task.t.__name__] != digest(Path(task.t.__file__)):
        raise ValueError("Different signed torque calculation")
    pair = [
        (a, b)
        for a, b in zip(record["changes"], record["changes"][1:], strict=False)
        if (a["word"], b["word"]) == (task.SOURCE, task.TARGET) and a["period"] == b["period"] == 16
    ]
    if len(pair) != 1:
        raise ValueError("Need the previously identified change")
    x, y = pair[0]
    if not Fraction(x["hi_n"], x["hi_d"]) == task.SHARE == Fraction(y["lo_n"], y["lo_d"]):
        raise ValueError("Different intersection")
    return library, (source.tables(library), source.blocked())


def run(reverse):
    library, problem = inputs()
    answer = task.prove(problem, reverse)
    words = set(answer["hybrids"]) | {item["word"] for item in answer["minima"].values()}
    for word in sorted(words):
        if not source.p.eligible(word) or source.p.assembly(word)[1]["mass_mDa"] != source.a.m.MASS:
            raise ValueError("Conditional winner fails physical checks")
    return dict(
        version="tooth-path-1",
        curve=PIN,
        library=library,
        designs=len(words),
        source_code=source.a.modules(task, task.q, task.q.ring, task.t, source),
        script=digest(Path(__file__)),
        **answer,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify"))
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    verify = args.phase == "verify"
    data = run(verify)
    if not verify:
        source.a.m.f.budget(REPORT.parent, args.reserve_gb, 2_000_000)
    source.s.record(REPORT, data, verify)
    print(data["designs"], [x["rise"] for x in data["proofs"].values()])
