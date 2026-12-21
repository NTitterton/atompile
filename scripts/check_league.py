"""Verify Cycle Play without the original model, motion files or compiled contact solver."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import check_cycles as verify
import cycle_panel as panel
import league_motions as sim
import league_moves as source
import league_package as pack
import league_screen as inputs
import numpy as np
import robust_results as grade
import robust_turns as rt

from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from nanollm.gears import cycle_game as game
from nanollm.gears.tournament import fingerprint


def regrade(rows, motions, cfg):
    grids = sim.virtual()
    found = {}
    count = 0
    for row in rows:
        brief = rt.MovingBrief(**json.loads(row["details"]))
        game.ProposalSet.from_row(row)
        if (
            brief.mesh != row["mesh"]
            or brief.support != row["support_nn"]
            or brief.goal != row["goal"]
            or brief.mesh not in grids
        ):
            raise ValueError("Modified operating point")
        grid = grids[brief.mesh]
        for p in row["proposals"]:
            entries = [
                (name, k)
                for phase, name, k in rt.conditions(grid, brief, p["code"], cfg)
                if phase == "primary"
            ]
            for record, (name, key) in zip(p["trials"], entries, strict=True):
                token = record["token"]
                if (
                    name != record["condition"]
                    or key.token != token
                    or token not in motions
                    or key != found.setdefault(token, key)
                ):
                    raise ValueError("Mismatched motion or case")
                raw = verify.measured(motions[token], key)
                trial = rt.regrade(raw, key, brief, grid.mesh)
                if (
                    trial["admissible"] != record["admissible"]
                    or trial["accurate"] != record["accurate"]
                    or grade.delivery(trial) != record["delivery"]
                    or grade.reasons(trial, brief.support) != record["failed"]
                ):
                    raise ValueError("Grade disagrees with motion")
                count += 1
    if found.keys() != motions.keys() or count != len(rows) * game.COUNT * len(game.CASES):
        raise ValueError("Unreferenced motion or missing case")
    contest = game.Competition(rows)
    v, w = game.payoffs([game.delivery(r) for r in rows])
    if not np.array_equal(w, -w.transpose(0, 2, 1)) or not np.isfinite(v).all():
        raise ValueError("Invalid game payoffs")
    for j in range(len(rows)):
        for left in range(game.COUNT):
            for right in range(game.COUNT):
                reward, value = contest.match(j, left, right)
                if value != (v[j, left], v[j, right]) or reward != (
                    w[j, left, right],
                    w[j, right, left],
                ):
                    raise ValueError("Wrong simultaneous choice grade")
    return dict(episodes=len(rows), motions=len(found), grades=count, matches=w.size)


def match_inputs(rows, requests, features):
    for row in rows:
        i = row["id"]
        if (
            i not in requests
            or rt.MovingBrief(**json.loads(row["details"])) != requests[i]["brief"]
        ):
            raise ValueError("Wrong request")
        view = game.ProposalSet.from_row(row)
        if (
            list(view.codes) != requests[i]["moves"]
            or list(view.logp) != requests[i]["logp"]
            or any(p["short"] != features[i][p["code"]] for p in row["proposals"])
        ):
            raise ValueError("Changed legal options, probabilities or features")


def check_demo(filename, folder):
    example = panel.read(filename)
    cfg = panel.read(rt.CFG)
    if (
        example["parent"] != cfg["machines"]
        or example["build"] != panel.read(folder / "robust-cycles.json")["plan"]["context"]
    ):
        raise ValueError("Not the original training motions")
    rows = [example["episode"]]
    _, requests, x, _ = inputs.train(folder)
    match_inputs(rows, requests, x)
    return regrade(rows, verify.unique(example["motions"], "token"), cfg)


def audit(directory, folder, sha):
    verify.verify_files(directory, sha)
    snapshot = Snapshot(directory, sha256=sha)
    cfg = panel.read(rt.CFG)
    rows = list(verify.rows(snapshot, "episodes"))
    motions = verify.unique(verify.rows(snapshot, "motions"), "token")
    spec, requests, x, meta = inputs.train(folder)
    if (
        list(requests) != [r["id"] for r in rows]
        or game.COUNT != 5
        or any(spec["training"][k] != v for k, v in game.RULE.items())
    ):
        raise ValueError("Different prompt order or rules")
    match_inputs(rows, requests, x)
    receipt = panel.read(folder / pack.CERT)
    raw = panel.read(folder / pack.MEASUREMENTS)
    stats = pack.summary(rows)
    expected = dict(
        physics=raw,
        proposals=panel.read(folder / source.SEAL),
        summary=stats,
        rule=game.RULE,
        short=dict(columns=list(inputs.screen.COLUMNS), **meta),
        conditions=cfg,
    )
    counts = Counter(r["status"] for r in motions.values())
    if (
        receipt["parent"] != cfg["machines"]
        or receipt["sha256"] != snapshot.sha256
        or stats != receipt["summary"]
        or receipt["measurements"] != fingerprint(raw)
        or raw["statuses"] != dict(counts)
        or raw["steps"] != sum(r["steps"] for r in motions.values())
        or raw["features"] != fingerprint(meta)
        or any(
            panel.read(snapshot.root / "provenance" / (name + ".json")) != record
            for name, record in expected.items()
        )
    ):
        raise ValueError("Different dataset, summaries or provenance")
    jobs, _ = sim.schedule(requests, cfg)
    plan = raw["plan"]
    if sim.identify(expected["proposals"], jobs, plan["compiled"]) != plan:
        raise ValueError("Changed solver or schedule")
    checked = regrade(rows, motions, cfg)
    return dict(
        sha256=sha,
        requests=expected["proposals"]["order"],
        short=raw["features"],
        motion_context=plan["context"],
        **checked,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--sha256")
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.directory is not None:
        if (
            not args.sha256
            or args.out
            and args.out.resolve().is_relative_to(args.directory.resolve())
        ):
            p.error("Pin a full build and keep the audit outside the dataset")
        result = audit(args.directory, args.reports, args.sha256)
    else:
        result = check_demo(pack.DEMO, args.reports)
    if args.out:
        atomic_json(args.out, result)
    print(result)
