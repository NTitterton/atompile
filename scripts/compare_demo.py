"""Check every assembly under all 15 stresses on two different builds and three steps."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import demo_trials

from atompile.fetch import digest
from nanollm.demo import BRIEF, CONDITIONS, FILES, RECORD
from nanollm.gears import panel, transfer
from nanollm.gears.mount_report import verify_trial
from nanollm.synthesis import space
from nanollm.synthesis.design import decode
from nanollm.synthesis.outcomes import work


def load(path):
    doc = json.loads(path.read_bytes())
    info = doc["study"]
    if (
        info["script"] != digest(Path(demo_trials.__file__))
        or info["version"] != "demo-steps-v1"
        or info["intervals_ps"] != list(demo_trials.INTERVALS)
        or any(len(cases) != 15 or "half_step" in cases for cases in info["trials"].values())
        or set(info["proposals"]) != set(info["trials"])
    ):
        raise ValueError("Unexpected panel or scoring protocol")
    if (
        info["source"] != transfer.source_hashes()
        or any(digest(p) != FILES[p] for p in (BRIEF, RECORD, CONDITIONS))
        or not {"greedy", "adjusted"} <= set(info["proposals"]) <= {"greedy", "adjusted", "custom"}
    ):
        raise ValueError("Changed simulation or example inputs")
    request = space.Request.read(json.loads(BRIEF.read_bytes()))
    duty = SimpleNamespace(
        load=request.load, pitch=request.pitch, goal=request.goal, support=request.support
    )
    cases = panel.conditions(json.loads(CONDITIONS.read_bytes()), duty)
    del cases["half_step"]
    fields = json.loads(RECORD.read_bytes())["observations"]["fields"]
    choices = [[int(code[1:]) for code in field["codes"]] for field in fields]
    moves = {}
    for key, program in info["proposals"].items():
        if info["trials"][key] != cases:
            raise ValueError("Different motor conditions")
        a, b, x, z, clock = decode(program, choices)
        moves[key] = [
            a,
            b,
            request.window.span + space.SPACING[x],
            request.window.axial + space.AXIAL[z],
            clock,
        ]
    grid = {
        (design, case, dt)
        for design, cases in info["trials"].items()
        for case in cases
        for dt in info["intervals_ps"]
    }
    rows = {}
    for r in doc["results"]:
        key = (r["design"], r["case"], r["dt_ps"])
        reference = key[2] == 0.01 or (key[1] == "nominal" and key[2] == 0.005)
        if key not in grid or key in rows or r["matches"] is not (True if reference else None):
            raise ValueError(f"Unmatched or repeated motion {key}")
        verify_trial(
            r["trial"],
            moves[key[0]],
            dict(start=0, **cases[key[1]]),
            dict(pitches=16, dt=key[2]),
            vars(duty),
        )
        rows[key] = r["trial"]
    if set(rows) != grid:
        raise ValueError("Missing motion")
    return info, rows


def compare(left, right):
    a, x = load(left)
    b, y = load(right)
    if (
        any(a[k] != b[k] for k in ("proposals", "trials", "source"))
        or a["compiled"] == b["compiled"]
        or any(
            a["files"][name][k] != b["files"][name][k]
            for name in a["proposals"]
            for k in ("pair.xyz", "pair.mol")
        )
    ):
        raise ValueError("Expected common assemblies and physics and two distinct builds")
    marks = {}
    for key in x:
        if x[key]["admissible"] != y[key]["admissible"]:
            print("Different verdicts", *key)
        marks.setdefault(key[:2], set()).update(r[key]["admissible"] for r in (x, y))
    print(
        "Agreements by step", sum(x[k]["admissible"] == y[k]["admissible"] for k in x), "of", len(x)
    )
    print(
        "Same verdict at all three steps on both builds",
        sum(len(s) == 1 for s in marks.values()),
        "of",
        len(marks),
    )
    for key, seen in marks.items():
        if len(seen) > 1:
            print("Unstable", *key)
    for key in a["proposals"]:
        for dt in a["intervals_ps"]:
            ids = [(key, c, dt) for c in a["trials"][key]]
            outcomes = [work([data[i] for i in ids]) for data in (x, y)]

            def diff(i):
                return abs(x[i]["peak_reaction_nn"] - y[i]["peak_reaction_nn"])

            measured = [
                i for i in ids if all(d[i].get("peak_reaction_nn") is not None for d in (x, y))
            ]
            peak = max(measured, key=diff, default=None)
            print(
                key,
                f"{dt * 1000:g} fs",
                *(f"{r['passed']}/15 {r['unconditional_delivery']:.6f}" for r in outcomes),
                f"max peak difference {diff(peak):.6f} nN {peak[1]}" if peak else "no paired peaks",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    args = p.parse_args()
    compare(args.first, args.second)
