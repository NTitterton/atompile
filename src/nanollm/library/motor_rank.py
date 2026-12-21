"""Portable program rankings for the powered study, independent of model code."""

from __future__ import annotations

import math

from nanollm.synthesis import space

from . import physical, ranking

MODELS = ("supervised", "self_play")


def fixed(values):
    """Mean over all support/goal variants in the supervised split, with stable ties."""
    groups = {"S8-S8": [], "S8-S16": [], "S16-S16": []}
    for req, scores in values.items():
        if len(scores) != 16 or not all(-1 <= v <= 1 for v in scores):
            raise ValueError("Invalid supervised motor rewards")
        groups[req.window.pair].append(scores)
    choices = {}
    for pair, rows in groups.items():
        if not rows:
            raise ValueError("Missing training pair")
        totals = [math.fsum(v) for v in zip(*rows, strict=True)]
        choices[pair] = max(range(len(totals)), key=totals.__getitem__)
    choices["S16-S8"] = choices["S8-S16"]
    return choices


def decisions(domain, reqs, archive, values, prior, constant, winner):
    if winner not in MODELS or any(
        type(v) is not int or not 0 <= v < 16 for v in constant.values()
    ):
        raise ValueError("Unknown checkpoint or fixed program")
    answers = []
    for i, (req, fields, old) in enumerate(zip(reqs, values, prior, strict=True)):
        pair = req.window.pair
        programs = physical.programs(req.window, archive)
        if (
            old["request"] != req.record()
            or old["index"] != i
            or programs != old["programs"][:16]
            or len(programs) != 16
            or set(fields) != set(MODELS)
            or type(old["actions"]["recommended"]) is not int
            or not 0 <= old["actions"]["recommended"] < 16
        ):
            raise ValueError("Different menus, methods or requests")
        actions = {
            m: ranking.best(ranking.distribution(domain.choices(pair), fields[m], programs))
            for m in MODELS
        }
        actions.update(
            powered=actions[winner],
            prescribed=old["actions"]["recommended"],
            restricted=old["actions"]["restricted"],
            fixed=constant[pair],
            center=0,
        )
        if any(type(v) is not int or not 0 <= v < 16 for v in actions.values()):
            raise ValueError("Control outside program library")
        answers.append(dict(index=i, request=req.record(), programs=programs, actions=actions))
    return answers


def rewards(block, req):
    from . import motor_score

    if req.record() != block["request"]:
        raise ValueError("Wrong deployment request")
    results = motor_score.ratings(block, req)
    return [space.robustness(group) for group in results]
