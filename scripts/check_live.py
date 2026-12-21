"""Run the real two-agent and single-agent interfaces, replay a match and export its design."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm import live
from nanollm.gears.tournament import fingerprint
from nanollm.library import motor_score
from nanollm.posttrain.arena import duel
from nanollm.synthesis import environment, portable, space

JOINT = ("057", "124", "206", "300", "412")
FIRST = ("060", "159", "200", "303", "400")
SEED = 1900


def check_episode(game, obs):
    actions = {}
    for who, tokens in zip(game.possible_agents, (JOINT, FIRST), strict=True):
        view = obs[who]
        if not game.observation_space(who).contains(view) or view["action_mask"].sum() != 120:
            raise ValueError("Invalid starting observation")
        actions[who] = live.action_for(view, tokens)
        if (
            not game.action_space(who).contains(actions[who])
            or live.program(view, actions[who]) != tokens
        ):
            raise ValueError("Invalid menu round trip")
    views, rewards, done, cut, info = game.step(actions)
    if not all(done.values()) or any(cut.values()) or game.agents:
        raise ValueError("Incorrect episode boundary")
    audit = game.audit()
    req = space.Request.read(audit["request"])
    cfg = audit["settings"]
    (row,) = audit["episodes"]
    if row["conditions"] != space.stresses(cfg, req, "play", 0):
        raise ValueError("Different installation errors")
    results = {}
    for who, a, tokens in zip(game.possible_agents, row["attempts"], (JOINT, FIRST), strict=True):
        v = views[who]
        if not game.observation_space(who).contains(v) or v["action_mask"].any():
            raise ValueError("Invalid closing observation")
        if tuple(space.program_codes(a["program"])) != tokens or info[who]["codes"] != tokens:
            raise ValueError("Mismatched agent or program")
        np.testing.assert_array_equal(v["programs"][0], np.array(tokens, dtype=int))
        panel = a["outcomes"]
        for j, (trial, case) in enumerate(zip(panel, row["conditions"], strict=True)):
            motor_score.diagnostics(
                trial, dict(pitches=16, dt=0.01), req, a["program"], case, cfg["motor"]
            )
            grade = motor_score.grade(trial, req)
            if (
                any(trial[k] != val for k, val in grade.items())
                or info[who]["passed"][j] != trial["admissible"]
                or bool(v["tests"][0, j, 1]) != trial["admissible"]
            ):
                raise ValueError("Incorrect physical feedback")
        if a["utility"] != space.robustness(panel):
            raise ValueError("Changed worst-case score")
        first = panel[0]
        results[who] = dict(
            codes=list(tokens),
            reward=rewards[who],
            utility=a["utility"],
            passes=sum(t["admissible"] for t in panel),
            failures=[t["failures"] for t in panel],
            steps=sum(t["steps"] for t in panel),
            nominal={
                k: first[k]
                for k in (
                    "credit",
                    "delivery_fraction",
                    "load_work_ev",
                    "late_throughput",
                    "peak_reaction_nn",
                )
            },
        )
    if tuple(rewards.values()) != tuple(duel(*(a["utility"] for a in row["attempts"]))):
        raise ValueError("Wrong zero-sum payoff")
    return results, audit


def check_export(game, audit):
    with tempfile.TemporaryDirectory() as tmp:
        dest = game.export("left", Path(tmp) / "example")
        data = json.loads((dest / "match.json").read_bytes())
        if any(audit[k] != data[k] for k in audit) or tuple(data["codes"]) != JOINT:
            raise ValueError("Match and export differ")
        for k, sha in data["files"].items():
            if digest(dest / k) != sha:
                raise ValueError("Different exported design")
        nominal = json.loads((dest / "motor.json").read_bytes())
        measured = audit["episodes"][0]["attempts"][0]["outcomes"][0]
        if any(
            measured[k] != v for k, v in nominal.items() if k not in ("pair_sha256", "trace_sha256")
        ):
            raise ValueError("Export changed full-cycle nominal measurements")
        if (
            digest(dest / "motor.npz") != nominal.get("trace_sha256")
            or digest(dest / "pair.json") != nominal["pair_sha256"]
        ):
            raise ValueError("Wrong motor trajectory or pair hash")
        with np.load(dest / "geometry.npz", allow_pickle=False) as f:
            atoms = len(f["atomic_numbers"])
            bonds = len(f["bonds"])
        return dict(
            atoms=atoms, bonds=bonds, xyz=digest(dest / "pair.xyz"), mol=digest(dest / "pair.mol")
        )


def run():
    with live.LiveDuel(powered=True, full_cycle=True) as game:
        results, audit = check_episode(game, game.reset(seed=SEED)[0])
        print("PettingZoo", results, flush=True)
        design = check_export(game, audit)
        print("Export", design, flush=True)
        env = game.against(lambda view, rng: live.action_for(view, FIRST))
        obs, _ = env.reset(seed=SEED)
        _, reward, done, cut, _ = env.step(live.action_for(obs, JOINT))
        if (
            not done
            or cut
            or not math.isclose(reward, results["left"]["reward"])
            or game.audit() != audit
        ):
            raise ValueError("Single-agent and simultaneous match differ")
        print("Gymnasium replay identical", flush=True)
    return dict(
        version="live-assembly-v1",
        seed=SEED,
        settings=audit["settings"],
        request=audit["request"],
        conditions=audit["episodes"][0]["conditions"],
        players=results,
        design=design,
        audit_sha256=fingerprint(audit),
        same_gymnasium=True,
        torch_imported="torch" in sys.modules,
        code={
            Path(x.__file__).name: digest(Path(x.__file__)) for x in (environment, portable, live)
        },
        versions={k: version(k) for k in ("gymnasium", "pettingzoo", "numpy")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = run()
    if args.report:
        atomic_json(args.report, result)
    print(result["audit_sha256"])
