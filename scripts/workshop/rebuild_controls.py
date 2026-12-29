"""Compare self-play with four practical, equal-budget repair rules.

Only the primary 5 fs, 16-pitch grade enters this supplementary analysis.
The best rule may differ between score and all-eight success. The intervals
account for the fact that the leader is selected on this very panel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import guide, shim_game, shim_results, tables, torque
from atompile import rebuild_game as game
from atompile import rebuild_results as scores
from atompile.fetch import digest
from atompile.snapshot import Snapshot

RULES = game.METHODS
OUTCOMES = ("score", "complete")
TAIL = 100 * 0.10 / (2 * len(OUTCOMES) * len(RULES))
NEEDED = (("games", "train"), *scores.TABLES)


def interval(values, draws):
    """Paired bootstrap over installations, after averaging the seed contrasts."""
    x = values.mean(axis=0, dtype=float)
    samples = x[draws].mean(1)
    lo, hi = np.percentile(samples, [TAIL, 100 - TAIL])
    return dict(mean=float(x.mean()), low=float(lo), high=float(hi))


def comparison(rows, decisions):
    """Take the minimum of the differences and each simultaneous confidence bound."""
    n = len(rows)
    bootstrap = scores.draw(n)
    raw = scores.chosen_values(rows, decisions)
    endpoints = {}
    for metric in OUTCOMES:
        values = {
            name: x if metric == "score" else (x == 1.0).astype(float) for name, x in raw.items()
        }
        learner = values["league"]
        stats = {}
        for name in RULES:
            rule = values[name]
            d = learner - rule
            stats[name] = dict(
                control=float(rule.mean()),
                difference=interval(d, bootstrap),
                won=scores.counts(d > 0),
                lost=scores.counts(d < 0),
                tied=scores.counts(d == 0),
            )
        leader = max(q["control"] for q in stats.values())
        endpoints[metric] = dict(
            league=float(learner.mean()),
            controls=stats,
            best=leader,
            leaders=[name for name in RULES if stats[name]["control"] == leader],
            difference={
                field: min(q["difference"][field] for q in stats.values())
                for field in ("mean", "low", "high")
            },
        )
    return dict(
        sites=n,
        seeds=list(scores.SEEDS),
        draws=len(bootstrap),
        seed=scores.BOOTSTRAP,
        comparisons=len(RULES) * len(OUTCOMES),
        percentiles=[TAIL, 100 - TAIL],
        **endpoints,
    )


def examples(rows, decisions, control):
    """First steady reverse disagreement each way for the first seed. Report the denominators."""
    league = decisions.picks("league")[0, : len(rows)]
    rule = decisions.picks(control)[0, : len(rows)]
    physical = np.asarray([r["candidate"] for r in rows])
    passed = np.asarray([r["passed"] for r in rows], bool)
    sites = np.arange(len(rows))
    a, b = passed[sites, league], passed[sites, rule]
    distinct = physical[sites, league] != physical[sites, rule]
    same = np.all(a == b, axis=1)
    if ((~distinct) & (~same)).any():
        raise ValueError("Different verdicts for a common physical machine")
    first = []
    wins = a[:, 7] & ~b[:, 7]
    losses = ~a[:, 7] & b[:, 7]
    for label, eligible in (("league_pass", wins), ("control_pass", losses)):
        if eligible.any():
            first.append((label, int(np.flatnonzero(eligible)[0])))
    if not first and distinct.any():
        first.append(("different_machine", int(np.flatnonzero(distinct)[0])))

    def machine(row, i):
        return dict(
            move=game.MOVES[i],
            candidate=row["candidate"][i],
            passed=row["passed"][i],
            score=row["score"][i],
            request=game.request(row["installation"], game.MOVES[i]),
        )

    return dict(
        seed=scores.SEEDS[0],
        control=control,
        different_machines=int(distinct.sum()),
        different_pass_vectors=int((~same).sum()),
        league_only=(a & ~b).sum(axis=0).tolist(),
        control_only=(~a & b).sum(axis=0).tolist(),
        examples=[
            dict(
                id=rows[i]["id"],
                index=i,
                reason=why,
                league=machine(rows[i], int(league[i])),
                rule=machine(rows[i], int(rule[i])),
            )
            for why, i in first
        ],
    )


def report(db):
    panels, decisions = scores.read(db, verify_controls=True)
    rows = panels["test"]
    result = comparison(rows, decisions)
    control = result["score"]["leaders"][0]
    return dict(
        script=digest(Path(__file__)),
        manifest=db.sha256,
        **result,
        replay=examples(rows, decisions, control),
    )


def requests(dest, proof):
    """Write only the nominal assemblies and exact installation inputs, without verdicts."""
    dest.mkdir(exist_ok=False, parents=True)
    for item in proof["replay"]["examples"]:
        for role in ("league", "rule"):
            where = dest / f"{item['index']:04d}-{role}.json"
            with where.open("x", encoding="utf-8") as f:
                json.dump(item[role]["request"], f, allow_nan=False, indent=2)
                f.write("\n")


def reading(original, trial, folder):
    """Require identical rule verdicts, integration counts and scalar history on this host."""
    drive = original["drive"]
    result = trial["result"]
    keys = (
        *torque.RESULTS,
        "phase_std_teeth",
        "ideal_work_ev",
        "target_driver_rad_ps",
        "torque_pn_nm",
        "driver_inertia_ev_ps2",
        "follower_inertia_ev_ps2",
        "drag_ev_ps",
        "credit",
        "reason",
    )
    if (
        any(result.get(k) != original[k] for k in keys)
        or any(result[k] != original[k] for k in ("steps", "status", "admissible"))
        or result["failed" if drive == "speed" else "failures"] != original["failures"]
        or drive == "torque"
        and result["requested_steps"] != original["requested_steps"]
    ):
        raise ValueError("Different steps, work, extrema or verdict on replay")
    trace = trial["inspection"]
    if original["status"] == "unseated":
        if trace is not None:
            raise ValueError("Unexpected trajectory for an unseated launch")
        return
    name = f"{drive}-{original['case']}.npz"
    if (
        result["dt_ps"] != original["dt_ps"]
        or trace["file"] != name
        or digest(folder / name) != trace["sha256"]
    ):
        raise ValueError("Different step size or trace digest")


def replays(folder, proof, db):
    """Compare the optional fresh CPU recordings with the selected test measurements."""
    examples = proof["replay"]["examples"]
    wanted = {(e["id"], e[k]["candidate"]) for e in examples for k in ("league", "rule")}
    saved = {}
    for v in shim_results.rows(db, "measurements", "test"):
        if (v["id"], v["candidate"]) in wanted:
            key = v["id"], v["candidate"], v["drive"], v["case"]
            if key in saved:
                raise ValueError("Duplicate start")
            saved[key] = v
    if len(saved) != 8 * len(wanted):
        raise ValueError("Missing archived starts")
    for example in examples:
        for role in ("league", "rule"):
            item = example[role]
            dest = folder / f"{example['index']:04d}-{role}"
            doc = json.loads((dest / "result.json").read_bytes())
            if (
                doc["version"] != "nanollm-two-drives-v1"
                or doc["request"] != item["request"]
                or json.loads((dest / "request.json").read_bytes()) != item["request"]
                or doc["panel"] != "test"
                or doc["mode"] != dict(dt=0.005, pitches=16)
                or doc["score"] != item["score"]
                or digest(dest / "rotors.npz") != doc["geometry"]["sha256"]
                or set(doc["runs"]) != set(shim_game.STARTS)
            ):
                raise ValueError("Different machine, integration panel or grade")
            for drive in shim_game.STARTS:
                group = doc["runs"][drive]
                if set(group) != set(shim_game.CASES):
                    raise ValueError("Incomplete replay")
                for case in shim_game.CASES:
                    key = example["id"], item["candidate"], drive, case
                    if key not in saved:
                        raise ValueError("Unmatched physical launch")
                    reading(saved.pop(key), group[case], dest)
    if saved:
        raise ValueError("Unmatched recorded starts")
    return 8 * len(wanted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tables.DEFAULT)
    p.add_argument("--sha256")
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--replays", type=Path, help="Also compare saved 5 fs simulations with measurements/test"
    )
    p.add_argument("--requests", type=Path, help="Fresh folder for the comparison examples")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--verify", type=Path)
    a = p.parse_args()
    known = guide.read()["editions"].get("rebuild", {}).get("manifest")
    pin = a.sha256 or known
    if not pin:
        p.error("Use a trusted Rebuild manifest")
    if a.download:
        if not known or known != pin:
            p.error("Use the current public edition to download the tables")
        keys = (*NEEDED, ("measurements", "test")) if a.replays else NEEDED
        tables.obtain("rebuild", tables=keys, out=a.root, limit_mb=25 if a.replays else 10)
    db = Snapshot(a.root / "rebuild", sha256=pin)
    value = report(db)
    if a.replays:
        print("Verified fresh launches", replays(a.replays, value, db))
    if a.verify and json.loads(a.verify.read_bytes()) != value:
        raise ValueError("Changed Rebuild control comparison")
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
    if a.requests:
        requests(a.requests, value)
    for k in OUTCOMES:
        print(k, value[k]["leaders"], value[k]["difference"])
    print("Replays", [r["id"] for r in value["replay"]["examples"]])


if __name__ == "__main__":
    main()
