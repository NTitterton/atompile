"""Check completed motion tables and materialize the inertial design challenges."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from atompile.curriculum import write
from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm.gears.bank import GEARS
from nanollm.gears.kinetic import summarize
from nanollm.gears.moving import OUT
from nanollm.gears.surface import CLOCKS
from nanollm.posttrain.moving_arena import draw, recorded
from nanollm.posttrain.text import MODELS, Encoding


def freeze(config, dest, role, meshes=None):
    plan = json.loads(config.read_bytes())
    split = "train" if role == "play" else role
    summaries = {}
    counts = Counter()
    files = {}
    examples = []
    for mesh in GEARS[split] if meshes is None else meshes:
        table = recorded(mesh)
        summaries[mesh] = summarize(table)
        for clock in CLOCKS:
            path = OUT / split / f"{mesh}-k{clock}.parquet"
            files[path.name] = digest(path)
        for brief in draw(mesh, role, plan["per_mesh"][role], plan["version"]):
            ex = brief.example(table)
            if ex.split != split:
                raise ValueError("Wrong trajectory group")
            game = brief.payoffs(table)
            counts["nominal_possible"] += int(game.feasible[:, game.center].any())
            counts["robust_possible"] += int(game.feasible.all(axis=1).any())
            counts["no_nominal_preference"] += int(np.ptp(game.nominal) < 1e-7)
            counts["no_robust_preference"] += int(np.ptp(game.robust) < 1e-7)
            examples.append(ex)
    examples.sort(key=lambda ex: seed("order/" + ex.id))
    if not examples or len({ex.id for ex in examples}) != len(examples):
        raise ValueError("Missing or repeated prompts")
    target = dest / "drive" / (role + ".parquet")
    write(examples, target)
    tokens = {}
    for name in MODELS:
        codec = Encoding(name)
        lengths = [len(codec.prompt(ex.prompt)) for ex in examples]
        for code in examples[0].actions:
            codec.single(code)
        tokens[name] = dict(total=sum(lengths), maximum=max(lengths))
    info = dict(
        role=role,
        split=split,
        version=plan["version"],
        task="drive",
        config=digest(config),
        input_hashes=files,
        sha256=digest(target),
        count=len(examples),
        groups=Counter(ex.group for ex in examples),
        tokens=tokens,
        diagnostics=counts,
        motion=summaries,
    )
    atomic_json(target.with_suffix(".json"), info)
    print(role, info["count"], dict(counts), tokens, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/moving.json"))
    p.add_argument("--dest", type=Path, default=Path(".local/trial"))
    p.add_argument(
        "--roles", nargs="+", choices=["train", "validation", "test", "play"], required=True
    )
    p.add_argument("--meshes", nargs="+")
    a = p.parse_args()
    if a.meshes and a.dest.resolve() == Path(".local/trial").resolve():
        p.error("A partial check needs its own destination")
    for role in a.roles:
        freeze(a.config, a.dest, role, a.meshes)
