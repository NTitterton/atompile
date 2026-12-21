"""Test the two-times motor cap by keeping all four launches together."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import asdict
from pathlib import Path

import bevel_control as design
import bounded_results as bounded
import numpy as np

from atompile.fetch import atomic_json, digest

pair = bounded.paired
OUT = Path("reports/bevel-control.json")
TEMPERATURES = ("warm", "cold")


def group(cfg, stage, roles, rows):
    spec = cfg[stage]
    by_start = {}
    for label in TEMPERATURES:
        data = [r for r in rows if r["trial"]["cold"] == (label == "cold")]
        by_start[label] = pair.by_installation(data, roles, spec["cases"], spec["dt_ps"])
    if len(rows) != len(set(roles.values())) * spec["cases"] * 4:
        raise ValueError("Unexpected number of launches")
    result = {}
    for i in sorted(set(roles.values())):
        warm, cold = [by_start[k][i] for k in TEMPERATURES]
        for a, b in zip(pair.flat(warm), pair.flat(cold), strict=True):
            if (
                dict(a["trial"], cold=True) != b["trial"]
                or a["design"] != b["design"]
                or a["motor"] != b["motor"]
                or a["case"] != b["case"]
            ):
                raise ValueError("Mismatched warm and cold launch")
        credits = np.array(
            [[r["credit"] for r in (*a, *b)] for a, b in zip(warm, cold, strict=True)]
        )
        verdict = np.hstack((pair.checks(warm), pair.checks(cold)))
        result[i] = dict(
            warm=warm, cold=cold, credits=credits, passed=verdict, service=design.utility(credits)
        )
    return result


def profile(panel):
    u = panel["service"]
    ok = panel["passed"]
    return dict(
        cases=len(u),
        service=float(np.mean(u)),
        values=u.tolist(),
        complete=int(ok.all(1).sum()),
        passes=int(ok.sum()),
        launches=ok.size,
        **{k: bounded.profile(panel[k]) for k in TEMPERATURES},
    )


def contrast(x, y, spec=None):
    diff = x["service"] - y["service"]
    left, right = [p["passed"].all(1) for p in (x, y)]
    both = x["passed"] & y["passed"]
    a, b = [p["credits"][both] for p in (x, y)]
    delta = left.astype(int) - right.astype(int)
    r = dict(
        cases=len(diff),
        change=float(diff.mean()),
        per_case=diff.tolist(),
        gained=int(sum(delta > 0)),
        lost=int(sum(delta < 0)),
        common=int(sum(left & right)),
        neither=int(sum(~left & ~right)),
        complete_change=float(delta.mean()),
        common_launches=dict(
            count=int(both.sum()),
            game=pair.average(a),
            control=pair.average(b),
            change=pair.average(a - b),
        ),
        **{k: pair.difference(x[k], y[k]) for k in TEMPERATURES},
    )
    if spec is not None:
        r["bootstrap"] = pair.bootstrap(diff, dict(testing=spec))
        r["complete_interval"] = pair.bootstrap(delta, dict(testing=spec))
    return r


def resolution(coarse, fine):
    n = len(fine["service"])
    report = {k: pair.replicate(coarse[k][:n], fine[k]) for k in TEMPERATURES}
    a, b = coarse["passed"][:n], fine["passed"]
    delta = fine["service"] - coarse["service"][:n]
    return dict(
        **report,
        changed_pass=int((a != b).sum()),
        changed_complete=int((a.all(1) != b.all(1)).sum()),
        service_change=float(delta.mean()),
        max_service_error=float(abs(delta).max()),
    )


def details(stage, roles, systems):
    for i, p in systems.items():
        for label in TEMPERATURES:
            rows = pair.save_lines(stage, i, roles, p[label])
            for r, v in zip(rows, pair.flat(p[label]), strict=True):
                case = v["case"]
                yield dict(
                    **r,
                    **v["motor"],
                    **{k: v[k] for k in bounded.EXTRA},
                    utility=p["service"][case],
                    all_four=int(p["passed"][case].all()),
                )


def evaluate(ctx, roles, sets):
    cfg = ctx[0]
    menu = design.catalog(*ctx)
    programs = {}
    for i in sorted(set(roles.values())):
        pos, m = menu[i]
        programs[str(i)] = dict(
            design=asdict(design.study.candidate(ctx[2], pos, [0] * 7)), motor=asdict(m)
        )
    report = dict(protocol=design.PIN, roles=roles, programs=programs, panels={})
    lines = []
    prepared = {}
    for stage in design.STAGES[2:]:
        names = cfg[stage].get("roles", cfg["comparison"]["roles"])
        labels = {k: roles[k] for k in names}
        systems = group(cfg, stage, labels, sets[stage])
        prepared[stage] = systems
        controls = {
            k: contrast(
                systems[labels["game"]], systems[i], cfg["test"] if stage == "test" else None
            )
            for k, i in labels.items()
            if k != "game"
        }
        report["panels"][stage] = dict(
            roles=labels,
            measurements={str(i): profile(p) for i, p in systems.items()},
            game_minus=controls,
        )
        lines.extend(details(stage, labels, systems))
    report["primary"] = report["panels"]["test"]["game_minus"]["baseline"]
    report["resolution"] = {
        str(i): resolution(prepared["test"][i], p) for i, p in prepared["repeat"].items()
    }
    report["continuation"] = design.continuation(sets["test"], sets["duration"])
    if len(lines) != sum(len(rows) for rows in sets.values()) or not pair.complete(report):
        raise ValueError("Changed count or invalid measurement")
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=lines[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(lines)
    return report, text.getvalue().encode()


def summarize():
    ctx = design.settings()
    sets = {}
    records = {}
    for stage in design.STAGES:
        book = design.read(ctx, stage)
        records[stage] = dict(table=digest(design.archive(stage)), measurements=book["results"])
        if stage in design.STAGES[:2]:
            design.analyze(ctx, stage, book, False)
            records[stage]["decision"] = digest(design.choice_path(stage))
        else:
            sets[stage] = book["rows"]
    roles = design.previous("test")["roles"]
    r, table = evaluate(ctx, roles, sets)
    r.update(
        records=records,
        source={
            p.name: digest(p) for p in [Path(__file__), Path(bounded.__file__), Path(pair.__file__)]
        },
    )
    return r, table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report, table = summarize()
    path = OUT.with_suffix(".csv")
    if not a.verify and not path.exists():
        with path.open("xb") as f:
            f.write(table)
    if path.read_bytes() != table:
        raise ValueError("Different control measurements")
    report["table"] = digest(path)
    if not a.verify and not OUT.exists():
        atomic_json(OUT, report)
    if not design.play.same(report, design.records.read(OUT)):
        raise ValueError("Different control report")
    print(OUT, digest(OUT))
    print(report["primary"]["change"], report["primary"]["bootstrap"]["bounds"])


if __name__ == "__main__":
    main()
