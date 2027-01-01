"""Replay every decision on the previous drawing, without a motion simulator."""

from __future__ import annotations

import base64
from decimal import ROUND_HALF_EVEN, localcontext
from pathlib import Path

import numpy as np

from . import brake_choices as game
from . import eight_moves as e
from .fetch import digest

d, p = e.d, e.p
DESIGNERS = tuple(k for k in p.names() if k == "base" or k.startswith("designer-"))
FEATURES = p.COLS * 2
CELLS = e.N * FEATURES * len(DESIGNERS) * e.GROUPS
LIMIT = 9_000_000
REPORT = 3_000_000
FIRST = "shared"


def sources():
    return {**game.source(), e.__name__: digest(Path(e.__file__)), __name__: digest(Path(__file__))}


def groups(reverse):
    yield 0, FIRST
    for turn in range(1, e.MOVES):
        for player in e.NEURAL[::-1] if reverse else e.NEURAL:
            yield turn, player


def key(turn, player):
    if type(turn) is not int or (turn, player) not in groups(False):
        raise ValueError("Invalid decision group")
    return f"{turn}-{player}"


def batch_order(reverse):
    offsets = list(range(0, e.N, p.GROUP))
    return offsets[::-1] if reverse else offsets


def pack(values):
    if set(values) != set(DESIGNERS):
        raise ValueError("Expected all nine designers and the base model")
    out = {}
    for name, a in values.items():
        if (
            a.shape != (e.N, FEATURES)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 1e4
        ):
            raise ValueError("Unexpected raw score tensor")
        out[name] = base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
    return out


def unpack(raw):
    if set(raw) != set(DESIGNERS):
        raise ValueError("Missing or extra scores")
    values = {}
    for name, text in raw.items():
        if type(text) is not str or len(text) != (4 * FEATURES * e.N + 2) // 3 * 4:
            raise ValueError("Wrong score length")
        values[name] = np.frombuffer(base64.b64decode(text, validate=True), "<f4").reshape(
            e.N, FEATURES
        )
    if pack(values) != raw:
        raise ValueError("Noncanonical score encoding")
    return values


def forecast(values, player):
    if player not in e.NEURAL:
        raise ValueError("Unknown learned designer")
    stage = "league" if player == "simultaneous" else player
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_HALF_EVEN
        out = []
        for i, base in enumerate(values["base"]):
            if stage == "base":
                row = game.probabilities(base, None)
            else:
                parts = [
                    game.probabilities(values[f"designer-{stage}-{s}"][i], base) for s in p.SEEDS
                ]
                row = [sum(x) / len(parts) for x in zip(*parts, strict=True)]
            out.append(game.rounded(row))
    return out


def simulate(original, model, evaluate, reverse=False):
    """Call evaluate(turn, group, prompts) for scores before applying that move."""
    if len(original) != e.N:
        raise ValueError("Wrong initial wheel count")
    actions = {k: [] for k in e.PLAYERS}
    frames = {k: [list(original)] for k in e.PLAYERS}
    evidence = {}
    unique = set()
    for turn, who in groups(reverse):
        group = key(turn, who)
        actor = "league" if who == FIRST else who
        queries = e.queries(original, frames[actor][-1], turn, actor)
        unique.update(queries)
        raw = evaluate(turn, who, queries)
        values = unpack(raw)
        proof = {}
        for player in (e.NEURAL[::-1] if reverse else e.NEURAL) if who == FIRST else (who,):
            current = frames[player][-1]
            if (
                e.queries(original, current, turn, player) != queries
                or len(actions[player]) != turn
            ):
                raise ValueError("Prior moves disagree")
            rows = forecast(values, player)
            codes = [e.ACTIONS[game.winner(row)] for row in rows]
            actions[player].append(codes)
            frames[player].append(e.apply(current, turn, codes))
            proof[player] = d.stamp(rows)
        evidence[group] = dict(queries=d.stamp(queries), scores=d.stamp(raw), policies=proof)
    for turn in range(e.MOVES):
        for player in e.CONTROLS:
            current = frames[player][-1]
            queries = e.queries(original, current, turn, player)
            codes = game.tasks.controls(queries, model)[player]
            actions[player].append(codes)
            frames[player].append(e.apply(current, turn, codes))
    if (
        frames != e.paths(original, actions)
        or len(evidence) != e.GROUPS
        or actions["league"][0] != actions["simultaneous"][0]
        or frames["constant"][-1] != [d.REFERENCE] * e.N
    ):
        raise ValueError("Incomplete or inconsistent decisions")
    return dict(actions=actions, frames=frames, evidence=evidence, unique_model_prompts=len(unique))


def validate(job, runs, raw, trajectory, training):
    if (
        len(runs) != 2
        or set(raw) != set(trajectory["evidence"])
        or any(job["code"].get(k) != v for k, v in sources().items())
    ):
        raise ValueError("Invalid traversal or code inventory")
    seen = {}
    for reverse in (False, True):
        for (turn, player), block in zip(groups(reverse), runs[int(reverse)], strict=True):
            k = key(turn, player)
            proof = trajectory["evidence"][k]
            token = block["prefix"]["plan"]
            desc = token["tokens"]
            previous = seen.setdefault(k, block)
            if (
                block["key"] != k
                or block["job"] != job
                or block["order"] != list(DESIGNERS[::-1] if reverse else DESIGNERS)
                or block["batch_offsets"] != batch_order(reverse)
                or block["scores"] != proof["scores"]
                or block["scores"] != d.stamp(raw[k])
                or token["drafts"] != proof["queries"]
                or token["part"] != 0
                or token["mode"] != "repeat"
                or token["protocol"] != p.PIN
                or token["tokenizer"] != training["plan"]["tokenizer"]
                or token["revision"] != training["plan"]["revision"]
                or token["microbatch"] != p.MICRO
                or token["final_batch"] != p.GROUP
                or token["last_batch"] != 8
                or desc["width"] != p.WIDTH
                or desc["tokens"] != e.N * p.USED
                or desc["rows"] != e.N
                or desc["queries"] != p.COLS
                or desc["used"] != p.USED
                or desc["bytes"] != e.N * p.WIDTH * 2880 * 2
                or previous["prefix"]["plan"] != token
                or previous["prefix"]["sha256"] != block["prefix"]["sha256"]
                or not d.fingerprint(block["prefix"]["sha256"])
                or not d.fingerprint(block["tensor"])
                or previous["tensor"] != block["tensor"]
            ):
                raise ValueError("Changed input, model order, features or scores")


def receipt(job, original, board, training, raw, runs, pin):
    result = simulate(original, board["model"], lambda turn, who, _: raw[key(turn, who)])
    validate(job, runs, raw, result, training)
    return dict(
        version="eight-moves-1",
        job=job,
        raw=pin,
        scores=CELLS,
        groups=e.GROUPS,
        decisions=e.GAMES,
        questions=e.N * e.GROUPS,
        tokens=e.N * e.GROUPS * p.USED,
        checks=runs,
        **result,
    )


def locked(pin, *, deep=False):
    doc = d.read(e.ANSWERS, pin, REPORT)
    job = doc["job"]
    original = e.locked(job["plan"])
    if (
        doc["version"] != "eight-moves-1"
        or job["protocol"] != e.PIN
        or job["tasks"] != e.settings()["sources"][str(p.TASKS)]
        or any(job["code"].get(k) != v for k, v in sources().items())
        or not d.fingerprint(job["fit"])
        or e.TAPE.is_symlink()
        or digest(e.TAPE) != doc["raw"]
        or doc["scores"] != CELLS
        or doc["questions"] != e.GROUPS * e.N
        or doc["decisions"] != e.GAMES
        or e.paths(original, doc["actions"]) != doc["frames"]
    ):
        raise ValueError("Published trajectory changed")
    if deep:
        board, _, training, _ = game.experiment(job["tasks"], job["fit"])
        raw = d.read(e.TAPE, doc["raw"], LIMIT, packed=True)
        rebuilt = receipt(job, original, board, training, raw, doc["checks"], doc["raw"])
        if d.encode(rebuilt) != d.encode(doc):
            raise ValueError("Scores do not imply the recorded decisions")
    return doc, original
