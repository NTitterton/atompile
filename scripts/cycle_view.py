"""Build a self-contained inspection of one practice episode or the scored 96-request panel."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import check_league
import cycle_trials as tables
import shortlist_results as full

from atompile.fetch import digest
from nanollm.gears import cycle_exam as exam
from nanollm.gears import cycle_report as ref
from nanollm.gears.cycle_game import Competition, ProposalSet

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TEMPLATE = Path(__file__).with_suffix(".html")
MARK = "<!-- TURN_DATA -->"
VALUES = (
    "span_angstrom",
    "axial_angstrom",
    "clock",
    "load_pn_nm",
    "pitch_ps",
    "requested_pitches",
    "peak_reaction_nn",
    "ratio_fraction",
    "peak_phase_teeth",
    "min_r_over_sigma",
    "energy_error_fraction",
    "positive_work_ev",
    "delta_energy_ev",
    "load_work_ev",
    "delivery_fraction",
    "steps",
)


def readings(row, trial, lookup):
    m = lookup[trial["token"]]
    if m["mesh"] != row["mesh"] or m["dt_ps"] != 0.005:
        raise ValueError("Wrong mesh or numerical repeat in score")
    if trial["admissible"] and m["delivery_fraction"] != trial["delivery"]:
        raise ValueError("Wrong trial credit")
    return [
        trial["failed"],
        *[round(m[k], 9) if isinstance(m.get(k), float) else m.get(k) for k in VALUES],
        trial["token"],
    ]


def compact(row, lookup, alternative=None):
    game = Competition([row])
    q = ProposalSet.from_row(row)
    support = row["support_nn"]
    if f"keep reaction under {support:g} nN" not in q.prompt:
        raise ValueError("Inconsistent support limit")
    options = []
    for i, p in enumerate(row["proposals"]):
        t = p["trials"]
        a = p["short"]
        (reward, _), (utility, _) = game.match(0, i, 0)
        score = math.fsum(x["delivery"] for x in t) / 4
        options.append(
            dict(
                code=p["code"],
                likelihood=round(math.exp(p["logp"]), 9),
                short=round(a["all_passed"] * 36),
                mean=round(a["all_delivered"], 9),
                utility=round(utility, 10),
                score=round(score, 10),
                reward=round(reward, 10),
                readings=[readings(row, r, lookup) for r in t],
            )
        )
    if alternative is not None and alternative not in q.codes:
        raise ValueError("The new choice is outside the original menu")
    return dict(
        id=q.id,
        mesh=row["mesh"],
        prompt=q.prompt,
        limit=support,
        options=options,
        chosen=alternative,
    )


def practice():
    directory = ROOT / "examples/drive"
    check_league.check_demo(directory / "cycle-play.json", REPORTS)
    sample = exam.example()
    return compact(sample["episode"], {r["token"]: r for r in sample["motions"]})


def test_panel(folder):
    """Open the full test only after the separate evaluation has sealed the choices."""
    record = json.loads((folder / "league-evaluation.json").read_bytes())
    if (
        digest(folder / "league-choices.json") != record["choices"]
        or digest(folder / full.RESULT) != record["shortlist"]
    ):
        raise ValueError("Different held-out study")
    picks = json.loads((folder / "league-choices.json").read_bytes())["choices"]
    info = full.analyze(folder)
    raw = tables.read(folder / full.GRADES, info["files"][full.GRADES])
    rows = exam.questions()
    grades = ref.readings(raw.encode(), rows)
    source = tables.read(folder / full.READINGS, info["files"][full.READINGS])
    table = {}
    for r in csv.DictReader(io.StringIO(source)):
        table[r["token"]] = {
            k: (v if k in ("status", "mesh", "token", "reason") else json.loads(v) if v else None)
            for k, v in r.items()
        }
    requests = full.study.recover(folder)["requests"]
    results = []
    for verified, q in zip(requests, ref.episodes(rows, grades), strict=True):
        if q["id"] != verified["id"] or list(ProposalSet.from_row(q).codes) != verified["moves"]:
            raise ValueError("Changed request order")
        q["support_nn"] = verified["brief"]["support"]
        results.append(compact(q, table, picks[q["id"]]["joint.duel"]))
    return results


def render(data):
    page = TEMPLATE.read_text(encoding="utf-8")
    if page.count(MARK) != 1:
        raise ValueError("Missing or repeated data slot")
    text = json.dumps(
        dict(columns=["failed", *VALUES, "token"], rows=data),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    return page.replace(MARK, text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--test", action="store_true", help="Add the scored test set and joint picks")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = [practice()]
    if args.test:
        data.extend(test_panel(REPORTS))
    text = render(data).encode()
    if args.out.exists() or args.verify:
        if args.out.read_bytes() != text:
            raise ValueError("Different viewer at destination")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as f:
            f.write(text)
    print(len(data), "requests", len(text), "bytes", digest(args.out))
