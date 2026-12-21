"""Train which edit to try next by playing against a population of existing designs."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import league, mount_game, mount_report, speed, tournament

OPERATIONS = (
    "driver_row",
    "follower_row",
    "driver_reset",
    "follower_reset",
    "span",
    "axial",
    "register",
    "mount",
    "paired_cuts",
    "cross",
    "other_face",
)


def grid(limits):
    x, y, step = limits
    n = round((y - x) / step)
    if n <= 0 or n * step != y - x:
        raise ValueError("Invalid mounting lattice")
    return [x + i * step for i in range(n + 1)]


def legal(program, codes, limits):
    a, b, x, y, k = program
    return (
        a in codes
        and b in codes
        and x in grid(limits["span"])
        and y in grid(limits["axial"])
        and type(k) is int
        and 0 <= k < limits["clock"]
    )


def initial(anchor, prior):
    """Start all arms with the same 16 physical machines."""
    return [
        [*source[:2], source[2] + dx, source[3] + dy, (source[4] + dk) % 16]
        for source in (anchor, prior)
        for dx, dy, dk in (
            (0, 0, 0),
            (0, 0, 3),
            (0, 0, 8),
            (0, 0, 13),
            (-0.125, 0, 0),
            (0.125, 0, 0),
            (0, -0.5, 0),
            (0, 0.5, 0),
        )
    ]


def pick(rng, options):
    return options[int(rng.integers(len(options)))]


class Mutations:
    def __init__(self, masks, limits):
        self.limits = limits
        self.codes = sorted(masks)
        self.span = grid(limits["span"])
        self.axial = grid(limits["axial"])
        self.next = {}
        for i in self.codes:
            rest = [j for j in self.codes if i != j]
            d = min((i ^ j).bit_count() for j in rest)
            self.next[i] = [j for j in rest if (i ^ j).bit_count() == d]

    def propose(self, rng, op, parent, donor):
        a, b, x, y, k = parent

        def step(available, v, radius):
            i = available.index(v)
            return pick(rng, [q for q in available[max(i - radius, 0) : i + radius + 1] if q != v])

        if op == "driver_row":
            a = pick(rng, self.next[a])
        elif op == "follower_row":
            b = pick(rng, self.next[b])
        elif op == "driver_reset":
            a = pick(rng, self.codes)
        elif op == "follower_reset":
            b = pick(rng, self.codes)
        elif op == "span":
            x = step(self.span, x, 2)
        elif op == "axial":
            y = step(self.axial, y, 3)
        elif op == "register":
            k = int(rng.integers(self.limits["clock"]))
        elif op == "mount":
            x = step(self.span, x, 3)
            y = step(self.axial, y, 4)
        elif op == "paired_cuts":
            a = pick(rng, self.next[a])
            b = pick(rng, self.next[b])
        elif op == "cross":
            return [pick(rng, (v, q)) for v, q in zip(parent, donor, strict=True)]
        elif op == "other_face":
            y = step(self.axial, -y, 3)
            x = step(self.span, x, 3)
        else:
            raise ValueError("Unknown mutation")
        return [a, b, x, y, k]


def conditions(plan, name, bounds, index=None):
    settings = plan[name]
    if name == "training":
        rng = np.random.default_rng([settings["seed"], index, 467])
        load = rng.choice(settings["load"], size=2, replace=False).tolist()
        batch = dict(settings, load=load, seed=int(rng.integers(2**31)))
        return speed.cases(batch, bounds)
    return [dict(start=2)] + [
        c
        for j in range(settings["repeats"])
        for c in speed.cases(dict(settings, seed=settings["seed"] + j), bounds)
    ]


def value(rows, *, screen=False):
    """Feasibility and useful work with a small tie-break for near misses."""
    v = np.array(
        [
            0.55 * mount_game.credit(r) + 0.35 * float(r["admissible"]) + 0.05 * (1 + r["utility"])
            for r in rows
        ]
    )
    if not len(rows) or not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
        raise ValueError("Invalid reward")
    stress = v[1:] if screen else v
    by_speed = stress.reshape(-1, 4).mean(axis=0)
    score = 0.80 * float(stress.mean()) + 0.20 * float(min(by_speed))
    if screen:
        # Require a legal assembly at nominal duty at selection. Never lose the failed row.
        score = 0.90 * score + 0.10 * float(v[0]) - float(not rows[0]["admissible"])
    return round(score, 12)


def rank(archive):
    """Average across all visits, including the losing challenges."""
    return sorted(
        (
            dict(program=list(p), value=round(sum(s) / len(s), 12), visits=len(s))
            for p, s in archive.items()
        ),
        key=lambda r: (-r["value"], r["program"]),
    )


def proposals(plan, step, population, moves, prob):
    rng = np.random.default_rng([plan["training"]["seed"], step, 582])
    idx = rng.choice(len(OPERATIONS), size=len(population), p=prob)
    challengers = []
    for i, parent in enumerate(population):
        local_rng = np.random.default_rng([plan["training"]["seed"], step, 981, i])
        donor = pick(local_rng, [p for j, p in enumerate(population) if i != j])
        op = OPERATIONS[idx[i]]
        for _ in range(10):
            candidate = moves.propose(local_rng, op, parent, donor)
            if candidate != parent:
                break
        # A crossover between identical parents is a legitimate, zero-reward proposal.
        if not legal(candidate, moves.codes, moves.limits):
            raise ValueError("Invalid proposal")
        challengers.append(candidate)
    return idx, challengers


def play(folder, key, identity, programs, cases, stage, pool, env, verify):
    tasks = [(p, c, stage, False) for p in programs for c in cases]
    if verify and not (folder / key).is_file():
        raise FileNotFoundError(folder / key)
    result = tournament.execute(folder, key, identity, tasks, pool, env)
    if verify:
        for (p, c, _, _), row in zip(tasks, result, strict=True):
            mount_report.verify_trial(row, p, c, env.cfg[stage], env.cfg["duty"])
    n = len(cases)
    return [result[i : i + n] for i in range(0, len(result), n)]


def train(folder, identity, arm, env, plan, workers, verify):
    if arm not in plan["arms"]:
        raise ValueError("Unknown optimization arm")
    if not verify:
        folder.mkdir(exist_ok=True)
    population = initial(env.convert(env.cfg["anchor"]), env.convert(env.cfg["prior"]))
    base = sorted(env.original.values())
    moves = Mutations(base if arm == "standard" else env.codes, env.cfg["limits"])
    if len(population) != plan["training"]["members"] or any(
        not legal(p, base, moves.limits) for p in population
    ):
        raise ValueError("Incorrect initial population")
    model = league.Distribution.new(np.eye(len(OPERATIONS)))
    cfg = plan["policy"]
    history = []
    archive = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j in range(plan["training"]["rounds"]):
            prob = model.policy(cfg["exploration"])[1]
            indices, new = proposals(plan, j, population, moves, prob)
            trials = conditions(plan, "training", env.cfg["variation"], j)
            programs = [p for pair in zip(population, new, strict=True) for p in pair]
            rows = play(
                folder,
                f"train-{j:03}.json",
                identity,
                programs,
                trials,
                "training",
                pool,
                env,
                verify,
            )
            scores = [value(r) for r in rows]
            for p, s in zip(programs, scores, strict=True):
                archive[tuple(p)].append(s)
            # Both members face identical loads. Use the challenger half of the antisymmetric reward.
            rewards = league.duel(scores)[1::2]
            if arm != "fixed":
                grad = model.gradient(indices, rewards, cfg["exploration"], cfg["entropy"])
                model.update(grad, j + 1, cfg["rate"])
            winners = [programs[2 * i + int(rew > 0)] for i, rew in enumerate(rewards)]
            history.append(
                dict(
                    step=j,
                    trials=trials,
                    probabilities=prob.tolist(),
                    operations=indices.tolist(),
                    incumbents=population,
                    challengers=new,
                    scores=scores,
                    rewards=rewards.tolist(),
                    winners=winners,
                )
            )
            population = winners
            if not verify:
                print(
                    arm,
                    j + 1,
                    "wins",
                    int((rewards > 0).sum()),
                    "high",
                    round(max(scores), 4),
                    "mean",
                    round(float(np.mean(np.max(np.reshape(scores, (-1, 2)), axis=1))), 4),
                    flush=True,
                )
    unique = list(dict.fromkeys(map(tuple, population)))
    ranked = rank(archive)
    finalists = [list(p) for p in unique] + [
        r["program"] for r in ranked if tuple(r["program"]) not in unique
    ]
    count = plan["qualification"]["first"]
    if len(finalists) < count:
        raise ValueError("Not enough distinct finalists")
    output = dict(
        arm=arm,
        recipe=identity,
        history=history,
        ranked=ranked,
        finalists=finalists[:count],
        operations=dict(Counter(OPERATIONS[i] for h in history for i in h["operations"])),
    )
    speed.check(folder / "training.json", output, verify=verify)
    return output["finalists"]


def screen(folder, identity, arm, env, plan, stage, programs, workers, verify):
    cases = conditions(plan, stage, env.cfg["variation"])
    if len(programs) != plan[stage]["first"] or len(set(map(tuple, programs))) != len(programs):
        raise ValueError("Invalid list of contestants")
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, p in enumerate(programs):
            result = play(
                folder, f"{stage}-{i:03}.json", identity, [p], cases, stage, pool, env, verify
            )[0]
            rows.append(
                dict(
                    program=p,
                    score=value(result, screen=True),
                    nominal=mount_game.credit(result[0]),
                    **speed.summarize(result[1:]),
                )
            )
            if not verify:
                print(
                    arm,
                    stage,
                    i + 1,
                    "passes",
                    rows[-1]["passes"],
                    "score",
                    round(rows[-1]["score"], 4),
                    flush=True,
                )
    ranked = sorted(rows, key=lambda r: (-r["score"], r["program"]))
    speed.check(
        folder / (stage + ".json"),
        dict(arm=arm, recipe=identity, cases=cases, ranking=ranked),
        verify=verify,
    )
    return ranked


def run(folder, study, plan, workers, *, verify=False, arms=None):
    if (
        study["version"] != "speed-v1"
        or plan["version"] != "speed-search-v1"
        or plan["arms"] != ["expanded", "standard", "fixed"]
    ):
        raise ValueError("Unknown program space or control")
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    combined = dict(study, **plan)
    env = speed.FullArena(combined)
    version = tournament.version(combined)
    path = folder / "recipe.json"
    if verify:
        old = mount_game.read(path)["environment"]
        for name in ("_trajectory.so", "_contact.so"):
            version["source"][name] = old["source"][name]
        version["numpy"] = old["numpy"]
    record = dict(
        environment=version,
        geometry=env.archive(),
        index=list(OPERATIONS),
        study=study,
        plan=plan,
        script=digest(Path(__file__)),
        shapes=digest(Path(speed.__file__)),
        credit=digest(Path(mount_game.__file__)),
    )
    speed.check(path, record, verify=verify)
    identity = digest(path)
    chosen = {}
    active = arms or plan["arms"]
    for arm in active:
        dest = folder / arm
        pool = train(dest, identity, arm, env, plan, workers, verify)
        top = screen(dest, identity, arm, env, plan, "qualification", pool, workers, verify)
        finals = [r["program"] for r in top[: plan["selection"]["first"]]]
        final = screen(dest, identity, arm, env, plan, "selection", finals, workers, verify)
        chosen[arm] = final[0]
        if not verify:
            print("Selected", arm, chosen[arm], flush=True)
    if active == plan["arms"]:
        speed.check(folder / "locked.json", dict(recipe=identity, chosen=chosen), verify=verify)
    return chosen
