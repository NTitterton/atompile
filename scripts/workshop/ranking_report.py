"""Apply the frozen parent-weighted contrast on all six evaluation settings."""

import argparse
import json
from pathlib import Path

from atompile import ranking_results as results
from atompile.fetch import digest
from nanollm.workshop import ranking_loads as v


def grade(seal, test):
    if digest(v.k.MEASURES) != test:
        raise ValueError("Verify all the test calculations first")
    rows, training, doc, data = v.sealed(seal)
    v.regressions(training)
    matrices = v.load(seal, rows)
    return dict(
        version="edit-ranking-v1",
        menus=v.MENUS,
        protocol=v.k.PIN,
        choices=seal,
        fit=digest(v.k.FIT),
        original=digest(v.a.FIT),
        test=test,
        source={
            m.__name__: digest(Path(m.__file__)) for m in (results, results.g, results.a, v.c, v)
        }
        | {"script": digest(Path(__file__))},
        **results.grades(rows, matrices, training, doc, data),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--report", type=Path, default=v.k.REPORT)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = grade(a.seal, a.test)
    if a.record:
        with a.report.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    elif v.k.c.encode(result) != v.k.c.encode(v.k.read(a.report)):
        raise ValueError("Different ranking grades")
    print("score", digest(a.report))


if __name__ == "__main__":
    main()
