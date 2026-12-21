"""Recover the v1 GPT-OSS-120B proposals on every self-play drive without new inference."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cycle_panel as panel
import cycle_trials as tables
import numpy as np
import robust_turns as rt

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

CONFIG = panel.BASE / "configs/league-motions.json"
SOURCE = Path("runs/continuation/gpt-oss/rl")
MOVES = "league-moves.csv.gz"
SEAL = "league-moves.json"
MENU = transfer.GEAR_ACTIONS


def settings():
    spec = panel.read(CONFIG)
    cfg = panel.read(rt.CFG)
    if (
        digest(rt.CFG) != spec["conditions"]
        or cfg["machines"] != spec["machines"]
        or spec["role"] != "play"
        or spec["tasks"] != ["gear", "bearing", "drive"]
        or spec["phase"] != "primary"
        or tuple(cfg["cases"]) != tables.CASES
        or cfg["dt_ps"][0] != 0.005
        or spec["width"] != 5
        or len(MENU) != 75
    ):
        raise ValueError("Changed split or training physics")
    return spec, cfg


def drive(machines):
    return referenced(machines.root, machines.files, "data/design/play/drive.parquet")


def inputs(root, machines, spec):
    recipe = panel.read(root / "recipe.json")
    receipt = panel.read(root / "latest.json")
    results = panel.read(root / "result.json")
    epoch = spec["epoch"]
    opp = root / f"policy-{epoch}.safetensors"
    # The policy captured before the fifth epoch is the checkpoint after the fourth.
    if (
        digest(root / "recipe.json") != spec["recipe"]
        or recipe["model"] != "gpt-oss"
        or recipe["phase"] != "rl"
        or recipe["settings"]["rl"]["temperature"] != 1.0
        or receipt["recipe"] != spec["recipe"]
        or results["recipe"] != spec["recipe"]
        or receipt["league"][epoch] != spec["logp"]
        or digest(opp) != spec["logp"]
        or results["best_update"] != epoch
        or digest(root / f"epoch-{epoch}.safetensors") != spec["weights"]
        or digest(root / "best.safetensors") != spec["weights"]
    ):
        raise ValueError("Missing or mismatched policy")
    sizes = []
    for desc, task in zip(recipe["play"], spec["tasks"], strict=True):
        path = referenced(machines.root, machines.files, f"data/design/play/{task}.parquet")
        if digest(path) != desc["recipe"]["input_sha256"]:
            raise ValueError("Changed order or source of self-play prompts")
        sizes.append(desc["rows"])
    if sizes[-1] != spec["requests"]:
        raise ValueError("Changed number of drive requests")
    return opp, sizes


def top(logp, ids, n):
    valid = np.zeros(logp.shape[1], dtype=bool)
    valid[ids] = True
    x = logp[:, ids]
    if (
        len(ids) != len(MENU)
        or valid.sum() != len(ids)
        or not np.isfinite(logp).all()
        or (logp[:, ~valid] > -1e6).any()
        or (x < -1e6).any()
        or not (np.abs(np.exp(x.astype(float)).sum(axis=1) - 1) < 2e-6).all()
    ):
        raise ValueError("Not the legal conditional distribution")
    return np.argsort(-x, axis=1, kind="stable")[:, :n], x


def generate(root, source, spec):
    from safetensors.numpy import load_file

    from nanollm.posttrain.encode import ACTION_ID, ACTIONS

    machines = Snapshot(source, sha256=spec["machines"])
    opp, sizes = inputs(root, machines, spec)
    policy = load_file(opp)["logp"]
    if policy.dtype != np.float32 or policy.shape != (sum(sizes), len(ACTIONS)):
        raise ValueError("Unknown opponent layout")
    order, x = top(policy[-sizes[-1] :], [ACTION_ID[k] for k in MENU], spec["width"])
    for i, (ex, row) in enumerate(zip(examples([drive(machines)]), order, strict=True)):
        if ex.split != "train" or ex.task != "drive" or tuple(ex.actions) != MENU:
            raise ValueError("Unexpected example")
        moves = [MENU[j] for j in row]
        yield dict(id=ex.id, details=ex.details, moves=" ".join(moves), logp=x[i, row].tolist())


def decode(text, spec):
    out = {}
    for r in tables.rows(text):
        if tuple(r) != ("id", "details", "moves", "logp"):
            raise ValueError("Invalid fields")
        key = r["id"]
        brief = rt.MovingBrief(**json.loads(r["details"]))
        moves = r["moves"].split()
        scores = json.loads(r["logp"])
        if (
            len(bytes.fromhex(key)) != 32
            or key in out
            or brief.mesh not in rt.GEARS["train"]
            or len(set(moves)) != len(moves)
            or len(moves) != spec["width"]
            or not set(moves).issubset(MENU)
            or np.shape(scores) != (len(moves),)
            or not np.isfinite(scores).all()
            or np.exp(scores).sum() > 1.000002
            or list(range(len(moves)))
            != sorted(range(len(moves)), key=lambda j: (-scores[j], MENU.index(moves[j])))
        ):
            raise ValueError("Invalid self-play request")
        out[key] = dict(brief=brief, moves=moves, logp=scores)
    if (
        len(out) != spec["requests"]
        or Counter(x["brief"].mesh for x in out.values()) != dict.fromkeys(rt.GEARS["train"], 960)
        or len({x["brief"] for x in out.values()}) != len(out)
    ):
        raise ValueError("Changed self-play population")
    return out


def seal(spec, text, rows):
    return dict(
        plan=spec,
        csv=hashlib.sha256(text.encode()).hexdigest(),
        order=fingerprint([(k, asdict(r["brief"])) for k, r in rows.items()]),
        proposals=len(rows) * spec["width"],
        meshes=dict(Counter(r["brief"].mesh for r in rows.values())),
    )


def recover(folder):
    spec, cfg = settings()
    saved = panel.read(folder / SEAL)
    text = gzip.decompress((folder / MOVES).read_bytes()).decode()
    records = decode(text, spec)
    if seal(spec, text, records) != saved:
        raise ValueError("Changed training proposals")
    return saved, cfg, records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    a = p.parse_args()
    plan, _ = settings()
    csv = tables.csv_text(generate(a.source, a.machines, plan))
    data = decode(csv, plan)
    tables.save(a.reports / MOVES, csv)
    panel.source.write_once(a.reports / SEAL, seal(plan, csv, data))
    print(fingerprint(recover(a.reports)[0]), len(data), "training requests")
