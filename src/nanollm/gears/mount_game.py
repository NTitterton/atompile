"""A zero-sum game between a gear designer and an opponent choosing operating conditions."""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import softmax

from atompile.fetch import digest

from . import tournament

STAGES = ("development", "evaluation", "transfer")


def read(path):
    return json.loads(path.read_bytes())


def library(root, original, selected, plan):
    """Use only the 32 finalists and a fixed set of one-coordinate changes."""
    candidates = {}
    for arm in original["arms"]:
        subset = tournament.ranked(read(root / arm / "selection.json")["records"])
        if subset[0]["program"] != selected[arm]["program"]:
            raise ValueError("Finalist rank changed")
        for j, item in enumerate(subset):
            program = item["program"]
            if arm.startswith("mount") and any(program[:2]):
                raise ValueError("Edited mount control")
            variants = {"finalist": program}
            if j < plan["first"]:
                for axis, field in [(2, "span"), (3, "axial")]:
                    for sign in (-1, 1):
                        proposal = list(program)
                        proposal[axis] += sign * plan[field]
                        variants[f"{field}{sign:+d}"] = proposal
            for variant, value in variants.items():
                candidates.setdefault(tuple(value), []).append([arm, j, variant])
    return [dict(program=list(move), sources=ids) for move, ids in sorted(candidates.items())]


def conditions(plan, stage):
    """Balance the four signs of assembly error under three loads."""
    event = plan["protocol"][stage]
    counts = len(event["pitch"]) * event["repeats"]
    if counts % 4 or stage not in STAGES:
        raise ValueError("Require a multiple of four cases per stress group")
    training = stage == "development"
    starts = (0, 2, 4, 6) if training else (1, 3, 5, 7)
    rng = np.random.default_rng(event["seed"])
    variation = plan["variation"]
    cases = [dict(stratum=-1, trial={"start": 0 if training else 5})]
    regimes = []
    for group, (load, radial, axial) in enumerate(
        itertools.product(event["load"], (-1, 1), (-1, 1))
    ):
        regimes.append(dict(load=load, span_sign=radial, axial_sign=axial))
        cold = set(rng.choice(counts, counts // 4, replace=False).tolist())
        initial = rng.permutation(list(starts) * (counts // 4))
        for j, pitch in enumerate(event["pitch"] * event["repeats"]):
            trial = dict(
                start=int(initial[j]),
                load_pn_nm=load,
                pitch_ps=pitch,
                cold=j in cold,
                span_delta=radial * round(float(rng.uniform(0, variation["span"])), 6),
                axial_delta=axial * round(float(rng.uniform(0, variation["axial"])), 6),
                scale=round(float(rng.uniform(1 - variation["scale"], 1 + variation["scale"])), 6),
            )
            cases.append(dict(stratum=group, trial=trial))
    return dict(cases=cases, regimes=regimes)


def credit(row):
    if not row["admissible"]:
        return 0.0
    value = row["delivery_fraction"]
    if not row["accurate"] or row["status"] != "completed" or not 0 <= value <= 1.01000001:
        raise ValueError("Unbalanced work cannot receive delivery credit")
    return min(value, 1.0)


def payoff(values, groups, weights):
    """Rows are fixed machines. A column concentrates some exposure on one stress group."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    if (
        v.ndim != 2
        or not len(v)
        or not np.isfinite(v).all()
        or np.any(v < 0)
        or np.any(v > 1)
        or g.shape != (v.shape[1],)
        or g[0] != -1
        or np.any(g[1:] < 0)
        or len(set(g[1:])) < 2
        or not np.isclose(sum(weights.values()), 1, atol=1e-12, rtol=0)
        or min(weights.values()) < 0
    ):
        raise ValueError("Invalid work matrix or stress mixture")
    labels, counts = np.unique(g[1:], return_counts=True)
    if min(counts) != max(counts):
        raise ValueError("Unbalanced stress groups")
    stresses = np.stack([v[:, g == i].mean(axis=1) for i in labels], axis=1)
    return (
        weights["nominal"] * v[:, 0, None]
        + weights["mean"] * v[:, 1:].mean(axis=1, keepdims=True)
        + weights["challenger"] * stresses
    )


def equilibrium(m, steps, rate):
    """Entropic mirror-prox with two simultaneous best-response directions."""
    if m.ndim != 2 or not np.isfinite(m).all() or 0 in m.shape or steps < 1 or rate <= 0:
        raise ValueError("Invalid matrix game")
    x = np.zeros(m.shape[0])
    y = np.zeros(m.shape[1])
    p = x.copy()
    q = y.copy()
    curve = []
    for i in range(1, steps + 1):
        a = softmax(x + rate * (m @ softmax(y)))
        b = softmax(y - rate * (softmax(x) @ m))
        x += rate * (m @ b)
        y -= rate * (a @ m)
        p += (a - p) / i
        q += (b - q) / i
        if i == steps or (i & (i - 1)) == 0:
            low = float((p @ m).min())
            high = float((m @ q).max())
            curve.append(dict(step=i, lower=low, upper=high, gap=high - low))
    return p, q, curve


def exact(m):
    """Solve the maximin on the development matrix only, as an independent check."""
    n, k = m.shape
    result = linprog(
        np.r_[np.zeros(n), -1],
        A_ub=np.column_stack([-m.T, np.ones(k)]),
        b_ub=np.zeros(k),
        A_eq=np.array([np.r_[np.ones(n), 0]]),
        b_eq=[1],
        bounds=[(0, 1)] * n + [(None, None)],
        method="highs",
    )
    if not result.success or abs(float((result.x[:-1] @ m).min()) - result.x[-1]) > 1e-7:
        raise ValueError("Linear-program check failed")
    return float(result.x[-1])


def protocol(root, plan):
    saved = read(root / "recipe.json")
    cfg = saved["plan"]
    if (
        plan["version"] != "mount-game-v1"
        or cfg["version"] != plan["origin"]
        or list(plan["protocol"]) != list(STAGES)
        or len({p["seed"] for p in plan["protocol"].values()}) != 3
        or min(plan["block"], plan["refine"]["first"]) < 1
        or tournament.version(cfg) != saved
    ):
        raise ValueError("Malformed stress game or mismatched simulator")
    if not (root / "locked.json").is_file():
        raise ValueError("Missing pre-existing tournament lock")
    signature = digest(root / "recipe.json")
    selected = tournament.lock(root, cfg, signature)["selected"]
    candidates = library(root, cfg, selected, plan["refine"])
    new_cfg = {**cfg, **plan["protocol"]}
    if any(abs(m["program"][3]) + plan["variation"]["axial"] > 8 for m in candidates):
        raise ValueError("Invalid possible placement")
    description = dict(
        plan=plan,
        tooth_recipe=signature,
        tooth_lock=digest(root / "locked.json"),
        entrants=candidates,
        baselines={k: v["program"] for k, v in selected.items()},
        study=digest(Path(__file__)),
        development=conditions(plan, "development"),
    )
    return tournament.Arena(new_cfg), description


def measurements(root, stage, arena, programs, suite, identity, block, workers=None):
    if workers is not None:
        if not 1 <= workers <= 12:
            raise ValueError("One through twelve threads")
        (root / stage).mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(workers) if workers is not None else None
    results = []
    try:
        for index, move in enumerate(programs):
            path = root / stage
            data = []
            work = [(move, c["trial"], stage, False) for c in suite["cases"]]
            for at in range(0, len(work), block):
                chunk = work[at : at + block]
                name = f"{index:03d}-{at:03d}.json"
                if pool is None and not (path / name).is_file():
                    raise ValueError(f"Missing {stage} trial")
                values = tournament.execute(path, name, identity, chunk, pool, arena)
                data.extend(values)
            if workers is not None:
                print(
                    stage,
                    index + 1,
                    len(programs),
                    move,
                    sum(r["admissible"] for r in data),
                    "passes of",
                    len(data),
                    round(float(np.mean(list(map(credit, data)))), 5),
                    flush=True,
                )
            results.append(data)
    finally:
        if pool:
            pool.shutdown()
    return results


def select(description, results):
    plan = description["plan"]
    entrants = [r["program"] for r in description["entrants"]]
    work = np.array([[credit(row) for row in design] for design in results])
    if len(entrants) != len(work) or len({tuple(x) for x in entrants}) != len(work):
        raise ValueError("Mismatch between candidates and performance")
    m = payoff(work, [r["stratum"] for r in description["development"]["cases"]], plan["weights"])
    opt = plan["optimization"]
    p, q, curve = equilibrium(m, opt["steps"], opt["rate"])
    optimum = exact(m)
    check = curve[-1]
    if not check["lower"] - 1e-7 <= optimum <= check["upper"] + 1e-7 or check["gap"] > 0.005:
        raise ValueError("Self-play did not sufficiently approach the game value")
    ids = np.argsort(-p, kind="stable")[: opt["support"]]
    probabilities = p[ids] / p[ids].sum()
    w = plan["weights"]["nominal"]
    averages = w * work[:, 0] + (1.0 - w) * work[:, 1:].mean(axis=1)
    locations = {
        "nominal": int(work[:, 0].argmax()),
        "mean": int(averages.argmax()),
        "pure": int(m.min(axis=1).argmax()),
        "modal": int(ids[0]),
        **{f"mix{i}": int(j) for i, j in enumerate(ids)},
    }
    selected = {key: entrants[index] for key, index in locations.items()}
    for name in ("pure", "modal"):
        selected[name + "_uncut"] = [0, 0, *selected[name][2:]]
    choices = {**description["baselines"], **selected}
    return dict(
        development_digest=tournament.fingerprint(results),
        exact_value=optimum,
        progress=curve,
        designer=p.tolist(),
        challenger=q.tolist(),
        portfolio=dict(
            arms=[f"mix{i}" for i in range(len(ids))],
            weights=probabilities.tolist(),
            mass_before_truncation=float(p[ids].sum()),
            lower=float((probabilities @ m[ids]).min()),
        ),
        indices=locations,
        choices=choices,
        programs=[list(v) for v in sorted({tuple(p) for p in choices.values()})],
    )


def run(root, base, plan, workers, stage):
    if stage not in ("develop", "test", "all"):
        raise ValueError("Invalid game stage")
    arena, spec = protocol(base, plan)
    root.mkdir(exist_ok=True, parents=True)
    tag = root / "recipe.json"
    lock = root / "locked.json"
    if stage == "test" and not lock.exists():
        raise ValueError("Select policies before testing")
    tournament.save(tag, spec)
    development = measurements(
        root,
        "development",
        arena,
        [r["program"] for r in spec["entrants"]],
        spec["development"],
        digest(tag),
        plan["block"],
        None if stage == "test" else workers,
    )
    decision = select(spec, development)
    tournament.save(lock, decision)
    print("Locked", decision["indices"], decision["progress"][-1], flush=True)
    if stage == "develop":
        return
    for key in STAGES[1:]:
        suite = conditions(plan, key)
        file = root / (key + ".json")
        tournament.save(file, dict(signature=digest(lock), suite=suite))
        measurements(
            root, key, arena, decision["programs"], suite, digest(file), plan["block"], workers
        )
