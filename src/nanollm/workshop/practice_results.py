"""Recover machine practice answers from closed public studies, with no inference."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from atompile import (
    five_loads,
    practice,
    rebuild_game,
    rebuild_results,
    sector_tables,
    shim_results,
)
from atompile.fetch import digest
from atompile.snapshot import Snapshot

from . import practice_briefs as b

KEY = b.HOME / "key.json"
PROOF = Path("reports/practice-answers.json")
SOURCES = (
    "five-loads.json",
    "five-loads.json.gz",
    "small-rim.json",
    "small-rim-elastic.json",
    "small-rim-audit.json",
    "rebuild-dataset.json",
    "sectors-dataset.json",
    "shims-dataset.json",
    "compliance.json",
    "lighter-response.json",
)


def launch_data():
    doc = b.report("five-loads")
    raw = Path("reports/five-loads.json.gz")
    with gzip.open(raw) as stream:
        body = stream.read(50_000_001)
    if len(body) > 50_000_000 or b.sha(body) != doc["raw_sha256"]:
        raise ValueError("Different launch record")
    cfg, plan = b.rules("five-loads"), b.report("five-loads-plan")
    rows = json.loads(body)["measurements"]
    if len(rows) != 7680 or len(rows) != doc["launches"]:
        raise ValueError("Incomplete grid")
    full = five_loads.report(cfg, plan, rows)
    if full != doc["services"]:
        raise ValueError("Wrong torque curves")
    grid = {(k, r["body"], r["load_pN_nm"]): r for k, v in full.items() for r in v["comparisons"]}
    return grid, {tuple(q["key"]): q for q in rows}, cfg, plan["drawings"]


def status(result, measurement):
    k = result["status"]
    if k != "completed":
        if measurement["ok"] or measurement["blocked"]:
            raise ValueError("Early stop with a passing result")
        return b.LABELS.index(k)
    if not measurement["passed"]:
        return 4
    return 5 if measurement["blocked"] else 0


def forecast(data, records, cfg, plan):
    name, drive = data["body"], data["drive"]
    key = (
        "1.25fs",
        name,
        cfg["loads_pN_nm"].index(data["load"]),
        data["tooth"],
        drive,
        data["start"],
    )
    row = records[key]
    detail = five_loads.measure(row, cfg, plan[name]["moment_Da_A2"])
    raw = row["result"]
    label = status(raw, detail)
    if (label == 0) != detail["ok"]:
        raise ValueError("Inconsistent launch category")
    return dict(
        truth=label,
        rule=0,
        choices=[dict(action=k) for k in b.LABELS],
        evidence=dict(
            key=list(key),
            status=raw["status"],
            supply_eV=detail["supply_eV"],
            failures=raw["failed" if drive == "speed" else "failures"],
        ),
    )


def design(q, *, curves=None, angles=None):
    event = q["event"]
    options = []
    estimates = []
    null = None
    small = None
    if event == "diameter":
        small = b.rules("small-rim")
    for i, opt in enumerate(q["options"]):
        if opt is None:
            null = i
            options.append(dict(none=True, action="none", qualified=False, rank=None))
            continue
        mass = opt["mass_mDa"]
        uid = opt["body"]
        item = dict(none=False, mass_mDa=mass, action=uid)
        if event == "light":
            ok = b.static_pass(opt)
            if ok:
                estimates.append((mass, i))
            rank = [mass / 1000]
        else:
            cap = q["data"]["budget"]
            affordable = 100 * mass <= cap * 136335168
            if event == "output":
                load = opt["load"]
                p = curves[q["data"]["service"], uid, load]
                guarantee = p["guaranteed_pN_nm"]
                if p["mass_mDa"] != mass or (guarantee is not None) != (
                    p["passing_both"] == p["starts"]
                ):
                    raise ValueError("Different torque offer")
                item.update(
                    action=f"{uid}/{load}",
                    floor_pN_nm=guarantee,
                    minimum_power_nW=p["min_shared_power_nW"],
                    peak_input_eV=p["max_shared_input_eV"],
                    starts=p["starts"],
                    passing=p["passing_both"],
                    within_budget=affordable,
                )
                ok = affordable and guarantee is not None
                rank = [-guarantee, mass, p["order"], load] if ok else None
                if affordable:
                    estimates.append((-load, mass, i))
            elif event == "diameter":
                mark = angles[uid]["status"]
                if mark not in ("passed", "failed", "unresolved"):
                    raise ValueError("Unrecognized compliance status")
                ok = affordable and mark == "passed"
                item.update(diameter_A=opt["diameter_A"], within_budget=affordable, cycle=mark)
                rank = [
                    opt["diameter_A"],
                    mass,
                    opt["mask"],
                    small["bodies"].index(uid.split(".", 1)[1]),
                ]
                if affordable and b.static_pass(opt["previous"]):
                    estimates.append((*rank, i))
            else:
                raise ValueError("Wrong design exercise")
        item.update(qualified=ok, rank=rank if ok else None)
        options.append(item)
    if null is None or len(options) != 6:
        raise ValueError("Expected five designs and one option for none")
    return dict(choices=options, rule=min(estimates)[-1] if estimates else null)


def health():
    doc = b.report("small-rim")
    trials = b.report("small-rim-elastic")["judgments"]
    if (
        doc["plan"] != digest(Path("reports/small-rim-plan.json"))
        or doc["cycles"] != digest(Path("reports/small-rim-elastic.json"))
        or doc["audit"] != digest(Path("reports/small-rim-audit.json"))
        or len(doc["elastic"]) != 40
        or len(trials) != 36
        or any(doc["elastic"][k] != v for k, v in trials.items())
    ):
        raise ValueError("Changed diameter ratings")
    return doc["elastic"]


def game_inputs(shims, rebuild, sectors):
    mount = Snapshot(shims, sha256=b.settings()["shims_manifest"])
    sites = {q["id"]: q for q in shim_results.rows(mount, "games", "test") if q["stage"] == "test"}
    r = Snapshot(rebuild, sha256=b.report("rebuild-dataset")["sha256"])
    groups, _ = rebuild_results.read(r)
    repairs = {q["id"]: (s, q) for s, q in zip(groups["screen"], groups["test"], strict=True)}
    z = sector_tables.evidence(sectors, sha256=b.report("sectors-dataset")["sha256"])
    edits = {q["id"]: q for q in sector_tables.games(z, "test")}
    if (len(sites), len(repairs), len(edits)) != (256, 384, 440):
        raise ValueError("Different task source")
    return dict(mount=sites, repair=repairs, exchange=edits)


def game(q, source):
    event = q["event"]
    name = q["data"]["source"]
    row = source[event][name]
    draft = {}
    if event == "repair":
        screen, row = row
        if (
            all(screen["feedback"])
            or screen["prompt"] != q["text"]
            or screen["installation"] != row["installation"]
        ):
            raise ValueError("Different draft input")
        keep = rebuild_game.retained(screen)
        options = [
            dict(
                action=row["candidate"][i + 1],
                installed=int(j),
                installed_machine=row["candidate"][j],
                passed=row["passed"][j],
                screened=screen["passed"][i + 1],
            )
            for i, j in enumerate(keep)
        ]
        draft = dict(draft=row["passed"][0], feedback=screen["feedback"])
        rule = 0
    elif event == "mount":
        rule = 4
        options = [
            dict(action=row["candidate"][i], passed=bits) for i, bits in enumerate(row["passed"])
        ]
    elif event == "exchange":
        rule = max(range(6), key=lambda j: row["options"][j]["features"][-1])
        options = [
            dict(action=row["options"][i]["carbon_sha256"], passed=bits)
            for i, bits in enumerate(row["passed"])
        ]
    else:
        raise ValueError("Wrong game")
    if row["prompt"] != q["text"] or [practice.service(y) for y in row["passed"]] != row["score"]:
        raise ValueError("Changed game prompt or scores")
    return dict(rule=rule, source=name, choices=options, **draft)


def build(shims=b.SHIMS, rebuild=b.REBUILD, sectors=Path("artifacts/experiments/sectors")):
    cases = b.recover(practice.RECEIPT)
    sources = game_inputs(shims, rebuild, sectors)
    curves, records, cfg, plan = launch_data()
    judgments = health()
    items = []
    for case in cases:
        event = case["event"]
        if event == "forecast":
            out = forecast(case["data"], records, cfg, plan)
        elif event in practice.OPTIMIZE:
            out = design(case, curves=curves, angles=judgments)
        else:
            out = game(case, sources)
        items.append(dict(id=case["id"], event=event, **out))
    data = dict(version=practice.VERSION, receipt=practice.RECEIPT, items=items)
    practice.validate(data)
    return data


def receipt(data):
    checked = practice.validate(data)
    return dict(
        version="practice-answers-1",
        packet=practice.RECEIPT,
        key_sha256=b.sha(b.encode(data) + b"\n"),
        script=digest(Path(__file__)),
        scorer=digest(Path(practice.__file__)),
        inputs={k: digest(Path("reports") / k) for k in SOURCES},
        controls={
            name: practice.compare(checked, {}, {}, method=name) for name in practice.BASELINES
        },
    )
