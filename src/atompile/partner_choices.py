"""How sensitive are two players to the offer written beside their own?"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import compact_choices as old
from .fetch import digest

d, p, s = old.d, old.p, old.s
prior, paired = old.previous, old.paired
CFG = Path("configs/partners.json")
PIN = "15e0bc9f1a2b49373754a478fda3077276883a8757fea3478753557eb096bfba"
VERSION = "partners-v1"
TOKENS = Path("reports/partner-inputs.json")
REPORT = Path("reports/partner-choices.json")
RAW = d.archive(REPORT)
SCORES = Path("reports/partner-scores.json")
SOLVER = Path("src/nanollm/workshop/partner_choices.py")
CLI = Path("scripts/workshop/partner_choices.py")
N, SIZE = old.N, prior.SIZE
COLS = p.COLS
ARMS = prior.TEAMS
BANDS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14))
ENDS = {0: "shuffled", 15: "mirrored"}
BUDGETS = (1, 2, 4, 8, 16)
LIMIT = 24_000_000
ADDED = 14 * N * paired.WIDTH * len(old.PLAYERS)


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed pairing plan")
    cfg = json.loads(CFG.read_bytes())
    if (
        cfg["version"] != VERSION
        or cfg["drawings"] != N
        or N != 2 * SIZE
        or cfg["alternatives"] != COLS
        or cfg["assignments"] != COLS
        or tuple(cfg["roles"]) != p.ROLES
        or tuple(cfg["players"]) != ARMS
        or tuple(cfg["sizes"]) != BUDGETS
        or d.encode(cfg["groups"]) != d.encode(BANDS)
        or cfg["anchors"] != {str(k): v for k, v in ENDS.items()}
    ):
        raise ValueError("Unexpected groups or choices")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Different source " + name)
    return cfg


def source():
    return dict(reader=digest(Path(__file__)), solver=digest(SOLVER), script=digest(CLI))


def assign(pair, a):
    if type(a) is not int or not 0 <= a < COLS:
        raise ValueError("Expected an assignment from 0 to 15")
    cuts, openings = s.validate(pair)
    return tuple(cuts[i ^ a] for i in range(COLS)), openings


@lru_cache(maxsize=1)
def layouts():
    basis = s.orders("test", "shuffled")
    result = tuple(tuple(assign(v, a) for v in basis) for a in range(COLS))
    if len(basis) != N or any(result[k] != s.orders("test", v) for k, v in ENDS.items()):
        raise ValueError("Changed reference prompts")
    for panel in zip(*result, strict=True):
        if (
            len({pair for cuts, opens in panel for pair in zip(cuts, opens, strict=True)})
            != COLS**2
        ):
            raise ValueError("Missing combinations")
    return result


def group_indices(band):
    if type(band) is not int or not 0 <= band < len(BANDS):
        raise ValueError("Unknown group")
    return [2 * a + k for a in BANDS[band] for k in (0, 1)]


def inputs(groups):
    cfg = settings()
    fit = cfg["sources"][str(s.FIT)]
    earlier, trained = prior.fitted(fit)
    model = trained["plan"]
    if len(groups) != 2 * COLS:
        raise ValueError("Missing lists")
    for i, g in enumerate(groups):
        a, j = divmod(i, 2)
        old_group = earlier[2 + j]
        tokens = g["tokens"]
        base = {**old_group["tokens"], "inputs": tokens["inputs"], "prompts": tokens["prompts"]}
        section = p.sections("test")[j]
        expected = {
            **old_group,
            "tokens": base,
            "maps": d.stamp(layouts()[a][section]),
            "index": i,
            "assignment": a,
        }
        if d.encode(g) != d.encode(expected) or not all(
            d.fingerprint(tokens[k]) for k in ("inputs", "prompts")
        ):
            raise ValueError("Different token identities or pairing map")
        if a in ENDS:
            reference = earlier[2 * s.VIEWS.index(ENDS[a]) + j]
            if tokens != reference["tokens"] or g["maps"] != reference["maps"]:
                raise ValueError("Anchor ids or prompt hashes changed")
    for key in ("inputs", "prompts"):
        if len({x["tokens"][key] for x in groups}) != len(groups):
            raise ValueError("Unexpected identical prompt groups")
    return dict(
        version=VERSION,
        protocol=PIN,
        source=source(),
        plan=model["questions"],
        fit=fit,
        masks=COLS,
        drawings=N,
        contexts=N * COLS,
        markers=N * COLS * COLS,
        used=N * COLS * p.USED,
        tokenizer=model["tokenizer"],
        groups=groups,
    )


def registered(pin):
    record = d.read(TOKENS, pin)
    expected = inputs(record["groups"])
    if d.encode(record) != d.encode(expected):
        raise ValueError("Changed token receipt")
    return record


def require(anchor):
    if (
        anchor["primary"] is not True
        or anchor["prefix_matches"] != [True, True]
        or anchor["reversal"]["raw"]["scores"] != 291840
        or anchor["reversal"]["raw"]["bit_changes"] != 0
    ):
        raise ValueError("Require exact intact marker reversal including both prefixes")


def parent(doc, pin):
    anchor = old.locked(pin)
    require(anchor)
    if doc["plan"] != anchor["plan"] or doc["fit"] != anchor["job"]["fit"]:
        raise ValueError("Different drawings or training")
    return anchor


def task(doc, anchor, band):
    all_groups = [doc["groups"][k] for k in group_indices(band)]
    job = {
        **anchor["job"],
        "partners": dict(
            protocol=PIN,
            enrollment=d.stamp(doc),
            reference=d.stamp(anchor),
            band=band,
            inputs=d.stamp(all_groups),
            source=source(),
        ),
    }
    return job, all_groups


def counts(picks):
    """Disagreement = 120 minus the number of pairs of lists with the same winner."""
    if (
        picks.ndim != 2
        or picks.shape[0] != COLS
        or not picks.shape[1]
        or picks.dtype != np.int64
        or np.min(picks) < 0
        or np.max(picks) >= COLS
    ):
        raise ValueError("Use one physical choice per list")
    tally = np.eye(COLS, dtype=np.int64)[picks].sum(0)
    n = (tally > 0).sum(1)
    different = (COLS**2 - (tally * tally).sum(1)) // 2
    return dict(
        drawings=len(n),
        pairs=len(n) * 120,
        disagreements=int(different.sum()),
        varied=int((n > 1).sum()),
        distinct=np.bincount(n, minlength=17)[1:].tolist(),
        disagreement_by_drawing=different.tolist(),
    )


def pool(prob, maps):
    """For one prompt keep the first displayed maximum. For ties after pooling use physical IDs."""
    if (
        prob.ndim != 3
        or prob.shape[0] != COLS
        or prob.shape[2] != COLS
        or not prob.shape[1]
        or prob.dtype != np.int64
        or maps.dtype != np.int64
        or prob.shape != maps.shape
        or np.any(np.sort(maps, axis=-1) != np.arange(COLS))
        or np.min(prob) < 0
        or np.max(prob) > p.SCALE
        or np.max(abs(prob.sum(2) - p.SCALE)) > 8
    ):
        raise ValueError("Incomplete menus or invalid probabilities")
    individual = np.take_along_axis(maps, prob.argmax(2, keepdims=True), axis=2)[:, :, 0]
    physical = np.take_along_axis(prob, np.argsort(maps, axis=2), axis=2)
    result = {}
    for size in BUDGETS:
        blocks = physical.reshape(-1, size, prob.shape[1], COLS).sum(1)
        ties = (blocks == blocks.max(2, keepdims=True)).sum(2) > 1
        top = blocks.argmax(2)
        selected = individual if size == 1 else top
        if not np.all(
            np.take_along_axis(blocks, selected[:, :, None], axis=2) == blocks.max(2, keepdims=True)
        ):
            raise ValueError("Winner outside the maxima")
        result[str(size)] = dict(
            winners=selected.tolist(),
            ties=int(ties.sum()),
            first_changed=int((selected != top).sum()),
            totals=d.stamp(blocks.tolist()),
        )
    final = result["16"]["winners"][0]
    return dict(
        budgets=result,
        compared=counts(individual),
        changed=int(np.count_nonzero(individual[0] != final)),
    )


def decide(values, anchor):
    if set(values) != set(range(COLS)) or any(
        set(v) != set(old.PLAYERS) or any(x.shape != (N, paired.WIDTH) for x in v.values())
        for v in values.values()
    ):
        raise ValueError("Incomplete assignment grid")
    tables = {r: {m: [] for m in ARMS} for r in p.ROLES}
    for a in range(COLS):
        forecast = prior.baseline.forecasts(values[a])
        for role in p.ROLES:
            for name in ARMS:
                tables[role][name].append(forecast["designer" if name == "base" else role][name])
    out = {}
    for j, role in enumerate(p.ROLES):
        mapping = np.asarray(layouts(), dtype=np.int64)[:, :, j, :]
        out[role] = {}
        for name in ARMS:
            item = pool(np.asarray(tables[role][name], dtype=np.int64), mapping)
            for k, v in ENDS.items():
                if item["budgets"]["1"]["winners"][k] != anchor["choices"][v][role][name]:
                    raise ValueError("Every reference answer must match")
            out[role][name] = item
    return out


def singles(anchor):
    raw = d.read(old.RAW, anchor["raw"], old.LIMIT, packed=True)
    groups, _ = prior.fitted(anchor["job"]["fit"])
    data = paired.verify(anchor["job"], groups, old.PLAYERS, raw, anchor["checks"])
    result = {}
    for k, view in ENDS.items():
        start = N * s.VIEWS.index(view)
        result[k] = {name: x[start : start + N] for name, x in data.items()}
    return result


def receipt(doc, anchor, raw, checks, archive):
    names = {str(i) for i in range(len(BANDS))}
    if set(raw) != names or set(checks) != names or not d.fingerprint(archive):
        raise ValueError("Require fourteen schedules and checks")
    values = singles(anchor)
    for i, masks in enumerate(BANDS):
        key = str(i)
        job, groups = task(doc, anchor, i)
        samples = paired.verify(job, groups, old.PLAYERS, raw[key], checks[key])
        for record in checks[key].values():
            for row in record.values():
                if row["prefix"]["aligned"] != row["prefix"]["sha256"]:
                    raise ValueError("Unexpected ordering of hidden states")
        for j, a in enumerate(masks):
            if a in values:
                raise ValueError("Reused assignment")
            values[a] = {name: x[j * N : (j + 1) * N] for name, x in samples.items()}
    addition = sum(v.size for a, data in values.items() if a not in ENDS for v in data.values())
    if addition != ADDED:
        raise ValueError("Wrong number of additional logits")
    choices = decide(values, anchor)
    return dict(
        version=VERSION,
        protocol=PIN,
        inputs=d.stamp(doc),
        reference=d.stamp(anchor),
        raw=archive,
        checks=checks,
        choices=choices,
        assignments=COLS,
        plan=doc["plan"],
        new=addition,
        shared=old.READOUTS // 2,
        readouts=addition + old.READOUTS // 2,
    )


def locked(pin):
    report = d.read(REPORT, pin)
    doc = registered(report["inputs"])
    anchor = parent(doc, report["reference"])
    raw = d.read(RAW, report["raw"], LIMIT, packed=True)
    expected = receipt(doc, anchor, raw, report["checks"], report["raw"])
    if d.encode(report) != d.encode(expected):
        raise ValueError("Changed choices or score tape")
    return report
