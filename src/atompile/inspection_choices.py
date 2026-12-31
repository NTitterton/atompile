"""Decode and authenticate the single-inspection nominations without any edited outcomes."""

from __future__ import annotations

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import inspection_fit as a
from . import inspection_panels as panels
from .fetch import digest

p, dev = a.p, a.dev
D, T = a.D, a.T
LIMIT = 39_000_000
TAPE = p.PICKS.with_name(p.PICKS.name + ".gz")
GROUPS = tuple(range(p.EVAL // p.WIDTH))
MODELS = tuple((role, phase, seed) for role in a.ROLES for phase in p.PHASES for seed in p.SEEDS)
ARMS = tuple(f"{phase}-{seed}" for phase in p.PHASES for seed in p.SEEDS)
ROSTERS = {"designer": p.DESIGNERS + ARMS, "tester": p.TESTERS + ARMS}
WIDTH = {
    "base": a.COLS,
    **{f"{role}-{method}-{seed}": D if role == "designer" else T for role, method, seed in MODELS},
}
TOTAL = p.EVAL * len(p.CASES) * sum(WIDTH.values())


def source():
    return {m.__name__: digest(Path(m.__file__)) for m in (p, dev, a, panels, p.r, p.h)} | {
        __name__: digest(Path(__file__))
    }


def write(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def packed(array):
    return base64.b64encode(array.tobytes(order="C")).decode("ascii")


def unpacked(value, dtype, shape):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if type(value) is not str or len(value) != 4 * ((n + 2) // 3):
        raise ValueError("Invalid byte count")
    raw = base64.b64decode(value, validate=True)
    if len(raw) != n or base64.b64encode(raw).decode("ascii") != value:
        raise ValueError("Noncanonical score or nomination")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def check_scores(raw, n):
    if (
        type(n) is not int
        or not 1 <= n <= p.WIDTH
        or set(raw) != set(WIDTH)
        or any(
            v.shape != (n, WIDTH[k]) or v.dtype != np.float32 or not np.isfinite(v).all()
            for k, v in raw.items()
        )
    ):
        raise ValueError("One finite float32 readout per action required")


def pack(raw, n=p.WIDTH):
    check_scores(raw, n)
    return {k: packed(row.astype("<f4", copy=False)) for k, row in raw.items()}


def unpack(data, n=p.WIDTH):
    if type(n) is not int or not 1 <= n <= p.WIDTH or set(data) != set(WIDTH):
        raise ValueError("Missing model or extra readings")
    out = {
        k: unpacked(s, "<f4", (n, WIDTH[k])).astype(np.float32, copy=False) for k, s in data.items()
    }
    check_scores(out, n)
    return out


def parse_groups(text):
    if type(text) is not bytes or len(text) > LIMIT:
        raise ValueError("Expected a bounded inference archive")
    obj = json.loads(text)
    if (
        set(obj) != set(p.CASES)
        or any(set(v) != {str(i) for i in GROUPS} for v in obj.values())
        or write(obj) != text
    ):
        raise ValueError("Noncanonical predictions or missing groups")
    return obj


def read_archive(sha):
    if TAPE.is_symlink() or TAPE.stat().st_size > LIMIT or digest(TAPE) != sha:
        raise ValueError("Prediction archive failed verification")
    with gzip.open(TAPE, "rb") as source:
        return parse_groups(source.read(LIMIT + 1))


def vote(role, values, seen):
    if role == "designer":
        return values.argmax(1)
    if role == "tester":
        return p.r.top(values, seen)
    raise ValueError("Unknown role")


def trained(role, raw, seen, prior):
    """Vote over seed log probabilities. The eligibility mask uses the actual draft."""
    if role not in a.ROLES:
        raise ValueError("Invalid role")
    base = raw["base"][:, a.parts(D if role == "designer" else T)]
    keep = None if role == "designer" else seen > 0
    # Without an action-dependent table, raw GPT proposes the same start on every edit.
    simple = np.broadcast_to(base[:, None, :], (len(base), D, T)) if keep is not None else base
    votes = {"base": vote(role, simple, seen)}
    for method in p.PHASES:
        total = np.zeros(prior.shape, dtype=np.float64)
        for seed in p.SEEDS:
            name = f"{method}-{seed}"
            scores = a.policy(raw[role + "-" + name], base, prior, keep).log
            votes[name] = vote(role, scores, seen)
            total += scores
        votes[method] = vote(role, total / len(p.SEEDS), seen)
    return votes


def block(words, seen, estimates, raw):
    p.r.check(words, seen, False)
    if set(raw) != set(p.CASES):
        raise ValueError("Must have both observed and shifted readouts")
    d, q, hazard = estimates
    control = {k: v.argmax(1) for k, v in d.items()}
    out = {}
    for case in p.CASES:
        check_scores(raw[case], len(words))
        out[case] = dict(
            designer={**control, **trained("designer", raw[case], seen, d["margin"])},
            tester={**q, **trained("tester", raw[case], seen, hazard)},
        )
    legal(out, seen)
    return out


def legal(proposals, seen):
    n = len(seen)
    if (
        seen.shape != (n, T)
        or seen.dtype != np.uint8
        or np.any(seen > 2)
        or not 0 < n <= p.EVAL
        or set(proposals) != set(p.CASES)
    ):
        raise ValueError("Wrong submission size")
    for mode, players in proposals.items():
        if set(players) != set(a.ROLES):
            raise ValueError("Missing role")
        for role, votes in players.items():
            if set(votes) != set(ROSTERS[role]):
                raise ValueError("Different competitor list")
            test = role == "tester"
            shape = (n, D) if test else (n,)
            for k, ids in votes.items():
                if (
                    ids.shape != shape
                    or ids.dtype != np.int64
                    or ids.min() < 0
                    or ids.max() >= (T if test else D)
                ):
                    raise ValueError("Unknown edit or inspection")
                if test and not np.take_along_axis(seen, ids, axis=1).all():
                    raise ValueError("Inspection must be of a working start")
                if (
                    mode != "observed"
                    and k
                    in (
                        "neighbors",
                        "binary",
                        "margin",
                        "ridge",
                        "binary-ridge",
                    )
                    and not np.array_equal(ids, proposals["observed"][role][k])
                ):
                    raise ValueError("Shifted readings must change only model inputs")


def decide(words, seen, archive, models):
    p.r.check(words, seen, False)
    if len(words) != p.EVAL or set(archive) != set(p.CASES):
        raise ValueError("Full panel required")
    blocks = []
    for i in GROUPS:
        sl = p.group(i, False)
        raw = {k: unpack(archive[k][str(i)]) for k in p.CASES}
        baseline = models.predict(words[sl], seen[sl])
        blocks.append(block(words[sl], seen[sl], baseline, raw))
    out = {
        k: {
            role: {
                name: np.concatenate([item[k][role][name] for item in blocks])
                for name in ROSTERS[role]
            }
            for role in a.ROLES
        }
        for k in p.CASES
    }
    legal(out, seen)
    return out


def record(proposals, seen):
    legal(proposals, seen)
    return {
        case: {
            role: {k: packed(v.astype(np.uint8)) for k, v in picks.items()}
            for role, picks in group.items()
        }
        for case, group in proposals.items()
    }


def read(data, seen):
    result = {
        case: {
            role: {
                k: unpacked(
                    v, np.uint8, (len(seen), D) if role == "tester" else (len(seen),)
                ).astype(np.int64)
                for k, v in picks.items()
            }
            for role, picks in group.items()
        }
        for case, group in data.items()
    }
    legal(result, seen)
    return result


def bound(path, pin):
    if path.is_symlink() or digest(path) != pin:
        raise ValueError("Changed registered file " + path.name)
    return json.loads(path.read_bytes())


def measured(panel, split, pin, picks=None):
    path = panels.OUT[split]
    note = bound(path, pin)
    raw = path.with_name(path.name + ".gz")
    groups = p.h.neighbor_results.archive(raw, note["archive"], panels.LIMIT)
    n = p.EVAL * (D if split == "alternatives" else 1)
    if (
        note["split"] != split
        or note["protocol"] != p.PIN
        or note["picks"] != picks
        or note["plan"] != digest(p.PLAN)
        or note["drawings"] != n
        or note["measurements"] != n * T
        or note["repeats"] != n * T
        or note["payload"] != sha256(p.h.neighbor_results.encode(groups)).hexdigest()
    ):
        raise ValueError("Different measurements")
    rows = panels.rows(panel, split, groups)
    items = [v for row in rows for v in row]
    flags = p.h.states(items).reshape(p.EVAL, -1, T)
    if (
        len(items) != n
        or int((flags > 0).sum()) != note["passed"]
        or int((flags == 2).sum()) != note["reserve"]
    ):
        raise ValueError("Incorrect readout totals")
    return flags


def before(panel_pin, first_pin):
    panel = bound(p.PLAN, panel_pin)
    if panel["protocol"] != p.PIN or panel["seed"] != p.SEED or panel["preserve"] != p.h.PLAN:
        raise ValueError("Unexpected draft source")
    seen = measured(panel, "initial", first_pin)[:, 0]
    p.r.check(panel["drafts"], seen, False)
    return panel, seen


def experiment(plan, first, fit):
    p.settings()
    panel, seen = before(plan, first)
    run = bound(p.FIT, fit)
    meta = run["plan"]
    training = bound(p.DEV, meta["inputs"])
    inputs = bound(p.TOKENS, meta["prompts"])
    if (
        meta["protocol"] != p.PIN
        or training["protocol"] != p.PIN
        or inputs["training"] != meta["inputs"]
        or inputs["protocol"] != p.PIN
        or run["adapters"] != len(MODELS)
        or run["rows"] != 122880
        or run["steps"] != 7680
    ):
        raise ValueError("Unexpected adapters")
    return panel, seen, run, training


def validate_runs(parts, archive, run):
    if set(parts) != set(p.CASES):
        raise ValueError("Missing inference mode")
    keys = ["base", *(f"{r}-{m}-{s}" for r, m, s in MODELS)]
    for case in p.CASES:
        matches = parts[case]
        if len(matches) != 2:
            raise ValueError("Two traversals required")
        for traversal, group in enumerate(matches):
            ids = list(GROUPS)[:: 1 - 2 * traversal]
            if [entry["part"] for entry in group] != ids:
                raise ValueError("Wrong group order")
            for item in group:
                ix = str(item["part"])
                proof = item["prefix"]
                orig = next(row for row in matches[0] if row["part"] == item["part"])["prefix"]
                if (
                    item["order"] != keys[:: 1 - 2 * traversal]
                    or proof["sha256"] != orig["sha256"]
                    or proof["plan"] != orig["plan"]
                    or proof["plan"]["mode"] != case
                    or proof["plan"]["part"] != item["part"]
                    or proof["plan"]["protocol"] != p.PIN
                    or proof["plan"]["revision"] != run["plan"]["revision"]
                    or proof["plan"]["tokenizer"] != run["plan"]["tokenizer"]
                    or item["scores"] != p.game.stamp(archive[case][ix])
                ):
                    raise ValueError("Readout, traversal or prompt mismatch")


def verify_picks(pin, picks, *, rebuild=False):
    """Before requesting edited outcomes authenticate the fixed nominations and scores."""
    doc = bound(p.PICKS, picks)
    if (
        doc["version"] != "inspection-choices-1"
        or doc["protocol"] != p.PIN
        or doc["plan"] != pin
        or doc["scores"] != TOTAL
        or doc["reader"] != source()
        or doc["inspections"] != len(p.CASES) * len(ROSTERS["tester"]) * D * p.EVAL
        or doc["edits"] != len(p.CASES) * len(ROSTERS["designer"]) * p.EVAL
    ):
        raise ValueError("Unregistered submission")
    panel, seen, run, training = experiment(pin, doc["initial"], doc["training"])
    if dev.mark(seen) != doc["seen"]:
        raise ValueError("Changed initial observations")
    votes = read(doc["decisions"], seen)
    saved = read_archive(doc["archive"])
    validate_runs(doc["runs"], saved, run)
    if rebuild:
        actual = decide(panel["drafts"], seen, saved, dev.deploy(training))
        if record(actual, seen) != doc["decisions"]:
            raise ValueError("Could not reconstruct every nomination")
    return panel, seen, votes
