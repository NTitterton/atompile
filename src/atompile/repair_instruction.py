"""Paired instruction change with the original protected weights and strict objective."""

from __future__ import annotations

import json
from pathlib import Path

from . import protected_choices as network
from . import protected_results as score
from .fetch import digest

p, g = network.p, network.g
SPEC = Path("configs/keep-every-pass.json")
PIN = "45d44506f7865a7c4de0f45fd36dfdf8766e9861af7cd04a9145ee2fb61a0e35"
TRANSFORMS = [
    ["Keep the change only for more passing starts.", "Keep every pass and fix a failed start."],
    ["Increase total passes.", "Allow no losses."],
]
PICKS = Path("reports/keep-every-pass.json")
TAPE = PICKS.with_name(PICKS.name + ".gz")
SCORES = Path("reports/keep-every-pass-result.json")
PRIMARY = "league"
N = p.N
IDS = tuple(range(network.CHUNKS))
WIDTH = network.WIDTH


def rules():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed instruction protocol")
    doc = json.loads(SPEC.read_bytes())
    if (
        doc["version"] != "keep-every-pass-1"
        or doc["changes"] != TRANSFORMS
        or doc["primary"] != PRIMARY
        or tuple(doc["players"]) != p.PLAYERS
        or doc["population"] != N
        or doc["group"] != WIDTH
        or doc["tokens"] != 357
        or doc["width"] != 384
        or doc["queries"] != 17
    ):
        raise ValueError("Different resolution, players or prompts")
    for src, stamp in doc["sources"].items():
        path = Path(src)
        if path.is_symlink() or digest(path) != stamp:
            raise ValueError("Changed instruction input " + src)
    return doc


def revise(prompt):
    if type(prompt) is not str:
        raise ValueError("Use the exact training question")
    for before, after in TRANSFORMS:
        if prompt.count(before) != 1 or after in prompt:
            raise ValueError("Missing or ambiguous instruction")
        prompt = prompt.replace(before, after)
    return prompt


def label(i):
    return network.key("observed", i)


def decode(plan, initial, stats, raw):
    if set(raw) != {label(i) for i in IDS}:
        raise ValueError("Missing or unexpected score panel")
    scores = network.estimates(plan, initial, stats)[0]["observed"]
    actions = {k: [] for k in p.PLAYERS}
    logs = []
    for i in IDS:
        cohort = network.window(i)
        priors = {k: v[cohort] for k, v in scores.items()}
        out, detail = network.read_network(plan["drafts"][cohort], raw[label(i)], priors)
        for k, v in out.items():
            actions[k].extend(v.tolist())
        logs.append(detail)
    validate(actions)
    return dict(
        actions=actions,
        diagnostics=logs,
        prior=g.stamp({k: v.tolist() for k, v in scores.items()}),
        logits_per_pass=network.ROW * N,
    )


def validate(actions):
    if set(actions) != set(p.PLAYERS) or any(
        type(row) is not list
        or len(row) != N
        or any(type(i) is not int or not 0 <= i < g.ACTIONS for i in row)
        for row in actions.values()
    ):
        raise ValueError("Need one valid edit for every gear and player")


def compare(initial, alternatives, original, explicit):
    """Use the same original start even when one player chose a different edit."""
    validate(original)
    validate(explicit)
    if (
        len(initial) != N
        or len(alternatives) != N
        or any(len(z) != 1 for z in initial)
        or any(len(z) != g.ACTIONS for z in alternatives)
    ):
        raise ValueError("Incomplete paired outcomes")
    results = {}
    for role in p.PLAYERS:
        rows = {}
        for key, actions in (("original", original), ("explicit", explicit)):
            rows[key] = [
                p.compare(before[0].passed, others[j].passed)
                for before, others, j in zip(initial, alternatives, actions[role], strict=True)
            ]
        counts = score.contrasts(rows, [("explicit", "original")])["explicit-minus-original"]
        changed = sum(a != b for a, b in zip(original[role], explicit[role], strict=True))
        if counts["left_only"] + counts["right_only"] > changed:
            raise ValueError("A fixed choice changed its score")
        results[role] = dict(
            changed=changed,
            explicit=score.summary(rows["explicit"]),
            original=score.summary(rows["original"]),
            difference=counts,
        )
    return dict(primary=results[PRIMARY]["difference"], players=results, resampling=p.SAMPLING)
