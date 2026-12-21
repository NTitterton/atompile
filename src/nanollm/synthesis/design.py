"""From a typed operating window to a deployable atom-edited rotor pair."""

from __future__ import annotations

import heapq
import math

from atompile.fetch import atomic_json, digest
from nanollm.gears import exchange

from . import questions, space, teachers


def validate(data):
    if set(data) != {"window", "support", "goal"} or not isinstance(data["window"], dict):
        raise ValueError("Specify one window, support and goal")
    w = data["window"]
    if (
        set(w) != {"pair", "span", "axial", "load", "pitch"}
        or any(type(w[k]) is not int for k in ("load", "pitch"))
        or any(type(w[k]) not in (int, float) for k in ("span", "axial"))
        or type(data["support"]) is not int
        or not isinstance(data["goal"], str)
        or not isinstance(w["pair"], str)
    ):
        raise ValueError("Invalid field type")
    return space.Request.read(data)


def decode(tokens, choices):
    if len(tokens) != 5 or any(
        not isinstance(t, str)
        or not t.isascii()
        or not t.isdigit()
        or len(t) != 3
        or t[0] != str(i)
        or int(t[1:]) not in choices[i]
        for i, t in enumerate(tokens)
    ):
        raise ValueError("Expected one valid three-digit token from each field")
    return [int(t[1:]) for t in tokens]


def best_products(logp, budget):
    """Exact top-k under the five conditionally independent fields without a Cartesian allocation."""
    if not 1 <= budget <= 32 or len(logp) != 5:
        raise ValueError("Invalid joint ranking parameters")
    partial = [(0.0, ())]
    for menu in logp:
        if not menu or any(not math.isfinite(p) or p > 1e-6 for p in menu.values()):
            raise ValueError("Missing or invalid field scores")
        partial = heapq.nsmallest(
            budget, ((total - p, move + (v,)) for v, p in menu.items() for total, move in partial)
        )
    return [dict(program=list(p), log_probability=-score) for score, p in partial]


def predict(designer, prompt, choices, budget=1, *, adjust_edit_prior=False):
    import torch

    logits = designer.logits(prompt)
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("Expected a finite next-token distribution")
    logp = []
    total = logits.double().logsumexp(0)
    mass = []
    for j, field in enumerate(choices):
        ids = [designer.codec.single(f"{j}{i:02d}") for i in field]
        scores = logits[ids].float()
        logp.append(dict(zip(field, scores.log_softmax(0).tolist(), strict=True)))
        mass.append(float((scores.double().logsumexp(0) - total).exp()))
    if adjust_edit_prior:
        from nanollm.tooth_prior import rank

        return rank(choices, [list(m.values()) for m in logp], budget), mass
    return best_products(logp, budget), mass


def proposals(adapter, domain, request, prompt, budget, *, adjust_edit_prior=False):
    from nanollm.posttrain.inference import Designer

    metadata = teachers.load(adapter / "assembly.json")
    key = request.window.pair
    choices = domain.choices(key)
    if metadata["fields"] != list(space.FIELDS) or metadata["choices"][key] != [
        list(v) for v in choices
    ]:
        raise ValueError("Incompatible deployment action space")
    designer = Designer.open(adapter, assembly=True)
    return predict(designer, prompt, choices, budget, adjust_edit_prior=adjust_edit_prior)


def design(
    spec,
    dest,
    *,
    adapter=None,
    manual=None,
    recorded=None,
    budget=1,
    pitches=None,
    dt=0.01,
    adjust_edit_prior=False,
    domain=None,
):
    if adjust_edit_prior and manual is not None:
        raise ValueError("Prior adjustment requires a prediction")
    if dest.exists():
        raise FileExistsError("Choose a fresh output directory")
    if (
        sum(x is not None for x in (adapter, manual, recorded)) != 1
        or not 1 <= budget <= 32
        or (manual is not None and budget != 1)
    ):
        raise ValueError("Supply an adapter, a recorded prediction or one complete program")
    if pitches is not None and not 1 <= pitches <= 64 or not 0.0025 <= dt <= 0.02:
        raise ValueError("Use 1 to 64 pitches and a 0.0025 to 0.02 ps step")
    req = validate(spec)
    domain = space.Domain() if domain is None else domain
    pair = req.window.pair
    reference = domain.measure((req, space.CENTER, {}, 2, 0.02))
    prompt = questions.prompt(req, reference)
    manifest = None
    if manual is not None:
        ranked = [dict(program=decode(manual, domain.choices(pair)), log_probability=None)]
        mass = None
    elif recorded is not None:
        from nanollm.replay import Recorded

        policy = Recorded.open(recorded, "assembly", spec)
        manifest = policy.data["adapter_sha256"]
        if adjust_edit_prior:
            from nanollm.replay import groups
            from nanollm.tooth_prior import rank

            menus = domain.choices(pair)
            fields = policy.validate(prompt, groups(menus))
            ranked = rank(menus, [f["logp"] for f in fields], budget)
            mass = [f["mass"] for f in fields]
        else:
            ranked, mass = policy.products(prompt, domain.choices(pair), budget)
    else:
        manifest = digest(adapter / "assembly.json")
        ranked, mass = proposals(
            adapter, domain, req, prompt, budget, adjust_edit_prior=adjust_edit_prior
        )
    attempts = []
    for entry in ranked:
        move = entry["program"]
        trial = (
            domain.measure((req, move, {}, 2, 0.02)) if move != list(space.CENTER) else reference
        )
        attempts.append(dict(**entry, codes=space.program_codes(move), screen=trial))
    selected = max(range(len(attempts)), key=lambda i: attempts[i]["screen"]["utility"])
    move = attempts[selected]["program"]
    d, f = pair.split("-")
    driver = domain.parts[d][move[0]]
    follower = domain.parts[f][move[1]]
    _, mount = domain.build(req.window, move)
    record = dict(
        request=req.record(),
        prompt=prompt,
        reference=reference,
        adapter_sha256=manifest,
        field_mass=mass,
        attempts=attempts,
        selection="greedy" if len(attempts) == 1 else "best_two_pitch_utility",
        program=move,
        rank=selected + 1,
        codes=space.program_codes(move),
    )
    if manual is not None:
        record["selection"] = "manual"
    if adjust_edit_prior:
        record["edit_prior"] = "teacher-slot-mixture-v1"
    if recorded is not None:
        record["recorded_sha256"] = digest(recorded)
    report = exchange.package(
        dest, driver, follower, mount, req, pitches=pitches, dt=dt, provenance=record
    )
    atomic_json(dest / "design.json", dict(**record, pair_sha256=digest(dest / "pair.json")))
    return report
