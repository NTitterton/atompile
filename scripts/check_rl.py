"""Compare both players' complete action coverage and rewards with the native games."""

from __future__ import annotations

import argparse
import json
import math
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm import drive_game, rl
from nanollm.library import arena


def check_drive(rows):
    game = rl.Duel(rows)
    reference = drive_game.DriveDuel()
    games = steps = longest = 0
    for number, row in enumerate(rows):
        for block in range(0, len(drive_game.ACTIONS), 5):
            native = reference.reset(row)
            obs, infos = game.reset(options=dict(index=number))
            for j in range(block, block + 5):
                actions = dict(left=j, right=74 - j)
                for player, v in zip(rl.PLAYERS, native, strict=True):
                    own = obs[player]
                    i = actions[player]
                    if (
                        not own["action_mask"][i]
                        or rl.codes(own, i) != (drive_game.ACTIONS[i],)
                        or rl.text(own) != v.prompt
                        or infos[player]["request_id"] != row.id
                        or own["remaining"] != v.remaining
                        or own["action_mask"].sum() != len(v.legal)
                    ):
                        raise ValueError("Wrong placement view")
                    longest = max(longest, len(v.prompt.encode()))
                native, expect, done = reference.step(
                    drive_game.ACTIONS[j], drive_game.ACTIONS[74 - j]
                )
                obs, reward, term, cut, infos = game.step(actions)
                steps += 1
                for a, v, r in zip(rl.PLAYERS, native, expect, strict=True):
                    if (
                        infos[a]["last"] != v.history[-1].line
                        or infos[a]["best"] != v.best.code
                        or infos[a]["utility"] != v.best.robust
                        or infos[a]["passed"] != v.best.passed
                        or obs[a]["action_mask"][actions[a]]
                        or reward[a] != r
                        or term[a] != done
                        or cut[a]
                    ):
                        raise ValueError("Different placement measurement, score or lifecycle")
            if game.agents or any(x["action_mask"].any() for x in obs.values()):
                raise ValueError("Incomplete placement game")
            games += 1
    return dict(
        requests=len(rows), matches=games, simultaneous_steps=steps, maximum_bytes_seen=longest
    )


def check_library(data, *, all_pairs=False):
    game = rl.Duel(data)
    count = longest = 0
    moves = range(arena.N)
    pairs = tuple(
        product(moves, repeat=2) if all_pairs else zip(moves, reversed(moves), strict=True)
    )
    for number, row in enumerate(data.observations):
        for left, right in pairs:
            actions = dict(left=left, right=right)
            obs, infos = game.reset(options=dict(index=number))
            for a, i in actions.items():
                if (
                    rl.text(obs[a]) != row.prompt
                    or not np.all(obs[a]["action_mask"])
                    or rl.codes(obs[a], i) != row.programs[i]
                    or infos[a] != dict(request_id=row.request_id)
                ):
                    raise ValueError("Different library request")
            longest = max(longest, len(row.prompt.encode()))
            expected = data.step(row, *actions.values())
            obs, reward, term, cut, infos = game.step(actions)
            margin = expected.utility[0] - expected.utility[1]
            payoff = 0.5 * ((margin > 0) - (margin < 0) + math.tanh(3 * margin))
            if (
                tuple(reward.values()) != expected.reward
                or expected.reward != (payoff, -payoff)
                or any(cut.values())
                or not all(term.values())
                or game.agents
                or tuple(x["utility"] for x in infos.values()) != expected.utility
                or any(x["action_mask"].any() or rl.text(x) or x["remaining"] for x in obs.values())
            ):
                raise ValueError("Different assembly scores or lifecycle")
            count += 1
    return dict(
        requests=len(data.observations),
        matches=count,
        simultaneous_steps=count,
        maximum_bytes_seen=longest,
    )


def check_work(data, motions):
    """Rebuild each 4:1 action value from its four primary trials, excluding refinements."""
    scores = {}
    for row in motions:
        if row["refined"]:
            continue
        key = row["request_id"], row["candidate"], row["challenge"]
        value = 0.0
        if row["admissible"]:
            useful, ideal = row["load_work_ev"], row["ideal_work_ev"]
            if not (math.isfinite(useful) and useful >= 0 and math.isfinite(ideal) and ideal > 0):
                raise ValueError("Invalid work measurement")
            value = min(1.0, useful / ideal)
        if key in scores or value != row["credit"]:
            raise ValueError("Repeated condition or different work credit")
        scores[key] = (tuple(row["codes"]), value)
    for obs in data.observations:
        for j, program in enumerate(obs.programs):
            values = []
            for k in range(4):
                codes, value = scores.pop((obs.request_id, j, k), (None, None))
                if codes != program:
                    raise ValueError("Missing or mismatched trial")
                values.append(value)
            if data.utility(obs, j) != math.fsum(values) / 4:
                raise ValueError("Recorded work does not match game utility")
    if scores:
        raise ValueError("Unexpected trial")


def check_reducer(source, sha):
    import pyarrow.parquet as pq

    from atompile import reducer

    data = reducer.benchmark(source, sha256=sha)
    meta = json.loads((source / "manifest.json").read_bytes())
    files = {}
    for name in ("reducer_prompts", "reducer_scores", "reducer_motion"):
        key = reducer.path_for(name)
        if "tables" in meta:
            path, record = source / key, meta["tables"][name]
        else:
            rel = f"data/{name}/test/{key}"
            path, record = source / rel, meta["files"][rel]
        files[key] = digest(path)
        if files[key] != record["sha256"]:
            raise ValueError("Different benchmark table")
        if name == "reducer_motion":
            table = pq.ParquetFile(path)
            if table.metadata.num_rows != reducer.SCHEMAS[name][2]:
                raise ValueError("Partial 4:1 trajectories")
            check_work(data, table.read().to_pylist())
    return files, data


def run(task, source, sha=None):
    modules = [__file__, rl.__file__, drive_game.__file__ if task == "drive" else arena.__file__]
    if task == "drive":
        file = source / "environment/drive.json.gz" if source.is_dir() else source
        tables = rl._drive_input(source, sha)
        files = {file.name: digest(file)}
    elif task == "reducer":
        from atompile import reducer

        files, data = check_reducer(source, sha)
        modules.append(reducer.__file__)
    else:
        files = {
            path.name: digest(path)
            for split in arena.SPLITS
            for path, _ in arena.game_files(source, split, sha, powered=task == "powered")
        }
    results = {}
    for split in ("test",) if task == "reducer" else drive_game.SPLITS:
        if task == "drive":
            stats = check_drive(tables[split])
        elif task == "reducer":
            stats = check_library(data, all_pairs=True)
        else:
            stats = check_library(
                arena.Arena.open(source, split, sha=sha, powered=task == "powered")
            )
        print(split, stats, flush=True)
        results[split] = stats
    return dict(
        task=task,
        files=files,
        code={Path(m).name: digest(Path(m)) for m in modules},
        versions={k: version(k) for k in ("gymnasium", "pettingzoo", "numpy")},
        all_actions_tested_per_player=True,
        splits=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("drive", "library", "powered", "reducer"))
    p.add_argument("source", type=Path)
    p.add_argument("--sha256", help="Expected drive archive or snapshot manifest SHA-256")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    report = run(args.task, args.source, args.sha256)
    if args.report:
        atomic_json(args.report, report)
