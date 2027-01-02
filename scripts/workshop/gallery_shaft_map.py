"""Build a small, offline start map from the signed motor records at each shaft spacing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

from atompile import finer_mount as finer
from atompile.fetch import digest

if __package__:
    from . import finer_mount as source
    from . import gallery_split_results as first
else:
    import finer_mount as source
    import gallery_split_results as first

archive = finer.previous
RULES = archive.mount
OUT = Path("site/shaft-samples.js")
REPORT = Path("reports/gallery-shaft-map.json")
BEFORE = Path("site/split-results.js")
BASE = "2ca1bda54604128466fb0476da56a1c96554ef11d19deabd877253e346d5dfa2"
PREFIX = b"window.nanoShaftMap = "
LIMIT = 390_000
GEARS = (RULES.PARENT, RULES.CHILD)
ARMS = (*finer.SPANS, "step")
once = first.gallery.wheels.c.prior.movie.once
encode = source.encode


def sample(raw, ok, credit):
    if type(ok) is not bool or not raw or "startup" not in raw:
        raise ValueError("Missing measured drive")
    rows = [x["result"] for x in [raw["startup"], *raw["later"]]]
    steps = []
    if len(rows) > 3:
        raise ValueError("More than three intervals")
    for value in rows:
        checks = finer.limits(value)
        stats = [
            value[x]
            for x in ("late_throughput", "peak_reaction_nn", "min_r_over_sigma", "load_work_ev")
        ]
        if any(type(x) is not float or not math.isfinite(x) for x in stats):
            raise ValueError("Missing speed or work")
        steps.append([*stats, checks])
    if ok != (len(rows) == 3 and not any(p[4] for p in steps)):
        raise ValueError("Interval failures and launch label disagree")
    actual = math.fsum(k[3] for k in steps) / 3 if ok else 0.0
    if not math.isclose(actual, credit, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Wrong credited work")
    return [ok, credit, steps]


def read(path, sha, *, fine=None):
    if sha != finer.MANIFEST or digest(BEFORE) != BASE:
        raise ValueError("Use the signed Split Tolerance and Split Paths records")
    db = archive.evidence(path, sha256=sha)
    baseline = archive.replay(db)
    pins = dict(tolerance=sha, nominal=BASE, mount=finer.settings()["parent_report"])
    lookup = {}
    for a, b, s, _ in archive.shaft.records(db, archive.SPLIT):
        release, raw = archive.shaft.recover(b, s)
        w, arm, j, sign = finer.key(a)
        k = w, arm, j, sign, a["step"]
        if k in lookup or release["angle"] is None:
            raise ValueError("Unexpected reference launch")
        lookup[k] = sample(raw, b["passed"], b["credit_eV"])
    steps = tuple(finer.STEPS[:-1])
    summary = None
    if fine is not None:
        result = RULES.light.read(finer.OUT, fine)
        raw = source.io.store.read(finer.RAW, source.TOTAL)
        if digest(finer.RAW) != result["archive"]:
            raise ValueError("Unexpected motion records")
        env = source.load_archive(path, sha)
        score = source.grade(env, source.header(result["build"]), raw)
        if encode(dict(**score, archive=result["archive"])) != encode(result):
            raise ValueError("Different finer comparison")
        for case, r in zip(finer.TRIES, raw, strict=True):
            hit = source.audit(env, case, r["launch"])
            lookup[*case, finer.FINE] = sample(r["launch"]["raw"], hit["ok"], hit["work_eV"])
        steps = finer.STEPS
        summary = result["all_three"]
        pins.update(finer=fine, raw=result["archive"])
    app = json.loads(BEFORE.read_bytes()[len(first.PREFIX) :].strip().rstrip(b";"))
    if app["selected"] != GEARS[1]:
        raise ValueError("Different gallery winner")
    for name in GEARS:
        motion = app["wheels"][name]["motion"]
        for j, si in product(range(16), range(2)):
            direction = finer.DIRECTIONS[si]
            pair = [lookup[name, "chosen", j, direction, grid] for grid in steps[:2]]
            if all(x[0] for x in pair) != motion["grades"][si][j]:
                raise ValueError("Changed original passing position")
            for g, x in enumerate(pair):
                for row, old in zip(x[2], motion["intervals"][si][j][g], strict=True):
                    if row[0] != old[0] or row[3] != old[1]:
                        raise ValueError("Changed original late speed or work")

    def cell(w, a, j, s):
        available = steps[:2] if a == "step" else steps
        return [lookup[w, a, j, s, k] for k in available]

    cases = []
    for sign, j in product(finer.DIRECTIONS, range(16)):
        arms = [[cell(w, a, j, sign) for w in GEARS] for a in ARMS]
        cases.append(dict(opening=j, sign=sign, conditions=arms))

    def sets(n):
        return [
            [
                [item["opening"], item["sign"]]
                for item in cases
                if all(r[0] for cond in item["conditions"][:3] for r in cond[i][:n])
            ]
            for i in range(2)
        ]

    prior = sets(2)
    full = sets(len(steps))
    if set(map(tuple, prior[1])) - set(map(tuple, prior[0])) != set(
        map(tuple, baseline["decision"]["gained"])
    ) or list(map(len, prior)) != [28, 30]:
        raise ValueError("Changed original counts or recovered starts")
    if summary is not None and any(
        sorted(full[i]) != sorted(summary["scores"][w]["complete"]) for i, w in enumerate(GEARS)
    ):
        raise ValueError("Different finer verdict")
    if len(lookup) != (704 if fine else 512):
        raise ValueError("Incomplete records")
    return dict(
        version=1,
        wheels=GEARS,
        conditions=ARMS,
        steps=steps,
        cases=cases,
        pins=pins,
        earlier=list(map(len, prior)),
        combined=list(map(len, full)),
        launches=len(lookup),
        intervals=sum(len(x[2]) for x in lookup.values()),
    )


def bytes_for(data):
    body = PREFIX + encode(data).rstrip() + b";\n"
    if len(body) > LIMIT:
        raise ValueError("Check the gallery export size")
    return body


def build(path, sha, fine):
    if not archive.joined.valid(fine):
        raise ValueError("Sign all launches before export")
    d = read(path, sha, fine=fine)
    body = bytes_for(d)
    return body, encode(
        dict(
            program=digest(Path(__file__)),
            bytes=len(body),
            sha256=hashlib.sha256(body).hexdigest(),
            sources=d["pins"],
            counts=d["combined"],
            original=d["earlier"],
            cases=len(d["cases"]),
            launches=d["launches"],
            intervals=d["intervals"],
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=source.DEFAULT)
    p.add_argument("--manifest", required=True)
    p.add_argument("--finer", required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw, receipt = build(args.archive, args.manifest, args.finer)
    once(OUT, raw, args.verify)
    once(REPORT, receipt, args.verify)
    print(digest(OUT), digest(REPORT), len(raw))


if __name__ == "__main__":
    main()
