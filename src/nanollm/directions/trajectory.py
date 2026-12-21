"""Blind local-axis scoring for MD22 with two previously selected 120B adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from atompile import curriculum
from atompile import md22_motion as motion
from atompile.fetch import atomic_json, digest
from nanollm.local_axes import ACTIONS
from nanollm.posttrain import boundaries
from nanollm.session import DesignSession

from . import metrics


def questions(folder):
    request = folder / "prompts.json"
    data = motion.index.load(request)
    cfg = motion.plan()
    design = cfg["direction"]
    n = (
        len(cfg["trajectories"])
        * design["blocks_per_source"]
        * design["frames_per_block"]
        * design["sites_per_element"]
        * len(design["atomic_numbers"])
    )
    values = data["prompts"]
    if (
        data["plan"] != digest(motion.PLAN)
        or len(values) != n
        or len({v["id"] for v in values}) != n
        or any(
            set(v) != {"id", "prompt"} or v["id"] != motion.tasks.fingerprint(v["prompt"])
            for v in values
        )
    ):
        raise ValueError("Unexpected frame sample or changed prompt")
    return [SimpleNamespace(**r, actions=ACTIONS) for r in values]


def control(folder):
    rows = questions(folder)
    path = motion.TRAIN
    train = list(curriculum.examples([path]))
    if len(train) != 16384 or {ex.id for ex in train}.intersection(r.id for r in rows):
        raise ValueError("Incorrect training partition or matching training question")
    model = metrics.Radial.fit(train)
    labels = model.choose([row.prompt for row in rows])
    value = dict(
        training=digest(path),
        inputs=digest(folder / "prompts.json"),
        algorithm=digest(Path(metrics.__file__)),
        actions=[ACTIONS[j] for j in labels],
    )
    motion.store(folder / "radial.json", value)
    return dict(rows=len(rows), training=len(train), exact_train_prompts=0)


@torch.no_grad()
def scores(model, rows, budget):
    device = model.model.projection.weight.device
    result = [None] * len(rows)
    for j, batch in enumerate(boundaries.partitions(model.codec, rows, budget)):
        keys, tokens, lengths = boundaries.padded(batch, model.codec.pad, device)
        hidden = model.model.hidden(tokens)
        states = hidden[torch.arange(len(keys), device=device), lengths - 1]
        p, mass = metrics.distribution(*model.decoder.logits(states))
        for i, proba, valid in zip(keys, p, mass, strict=True):
            if result[i] is not None:
                raise ValueError("Duplicate prediction")
            result[i] = dict(id=rows[i].id, probability=proba.tolist(), legal_mass=float(valid))
        if (j + 1) % 12 == 0:
            print("Measured", sum(v is not None for v in result), "of", len(rows), flush=True)
    if any(r is None for r in result):
        raise ValueError("Incomplete predictions")
    return result


def predict(folder, models, budget):
    rows = questions(folder)
    if not 512 <= budget <= 12288:
        raise ValueError("Invalid inference batch budget")
    result = {}
    with DesignSession(models) as session:
        for role in motion.LEARNED:
            path = folder / (role + ".json")
            receipts = motion.adapter(models, role)
            policy = session[role]
            model = session._activate(role)
            pred = scores(model, rows, budget)
            deltas = []
            for i in (0, len(rows) // 2, len(rows) - 1):
                single = policy.predict(rows[i].prompt, ACTIONS, keep=len(ACTIONS))
                p = dict(zip(single["moves"], single["probabilities"], strict=True))
                a = np.asarray([p[k] for k in ACTIONS])
                b = np.asarray(pred[i]["probability"])
                deltas.append(
                    dict(
                        index=i,
                        total_variation=float(0.5 * np.abs(a - b).sum()),
                        top_agrees=bool(a.argmax() == b.argmax()),
                    )
                )
            value = dict(
                adapter=receipts,
                inputs=digest(folder / "prompts.json"),
                role=role,
                budget=budget,
                predictions=pred,
                single_prompt_checks=deltas,
            )
            if path.exists():
                motion.store(path, value)
            else:
                atomic_json(path, value)
            print(role, "complete", deltas, flush=True)
            result[role] = digest(path)
    return result
