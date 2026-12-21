"""Compare learned and uniform starting probabilities at matched simulation budgets."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from atompile.tasks import seed
from nanollm import replay
from nanollm.gears import mount_report, tournament
from nanollm.synthesis import design, questions, space, teachers

ARMS = ("uniform", "uniform_adapt", "model", "model_adapt")


def settings(plan):
    cfg = plan["sampling"]
    if (
        plan["version"] != "guided-search-v1"
        or not 1 <= cfg["keep"] <= cfg["elite"] <= cfg["width"] <= 32
        or not 1 <= cfg["rounds"] <= 10
        or not 0 < cfg["uniform"] <= 1
        or not 0 < cfg["temperature"] <= 10
        or min(cfg["previous_weight"], cfg["prior_weight"]) < 0
        or not cfg["previous_weight"] + cfg["prior_weight"] < 1
        or len(set(plan["seeds"])) != len(plan["seeds"])
        or not plan["seeds"]
        or set(plan["suite"]) != {"screen", "refine", "test"}
        or len({v["seed"] for v in plan["suite"].values()}) != 3
    ):
        raise ValueError("Invalid guided-search settings")
    return cfg


def scenario(plan, req, stage):
    """Same challenges for all search algorithms, with fresh odd starts for the full turns."""
    spec = plan["suite"][stage]
    variation = plan["variation"]
    rng = np.random.default_rng(seed(f"{spec['seed']}/{req.window.pair}"))
    driver, follower = (int(part[1:]) for part in req.window.pair.split("-"))
    odd = int(stage == "test")
    cases = [dict(start=odd)]
    kinds = ["nominal"]
    for kind, n in zip(("mount", "faster", "reverse"), spec["counts"], strict=True):
        starts = list(range(odd, driver, 2))
        rng.shuffle(starts)
        if not 0 <= n <= len(starts):
            raise ValueError("Invalid number of start positions")
        for i in range(n):
            case = dict(
                start=starts[i],
                span_delta=round(float(rng.uniform(-1, 1) * variation["span"]), 6),
                axial_delta=round(float(rng.uniform(-1, 1) * variation["axial"]), 6),
            )
            if kind == "faster":
                case.update(
                    pitch_ps=req.pitch * variation["speed_factor"],
                    load_pn_nm=round(req.load * variation["load_factor"]),
                    scale=1 + round(float(rng.uniform(-1, 1) * variation["scale"]), 6),
                )
            elif kind == "reverse":
                case.update(cold=True, load_pn_nm=-req.load)
            cases.append(case)
            kinds.append(kind)
    pitches = math.lcm(driver, follower) if spec["pitches"] == "cycle" else spec["pitches"]
    return dict(dt=spec["dt"], pitches=pitches, kinds=kinds, trials=cases)


def priors(choices, policy, prompt, cfg):
    fields = policy.validate(prompt, replay.groups(choices))
    uniform, learned = [], []
    for f in fields:
        score = np.asarray(f["logp"]) / cfg["temperature"]
        scaled = np.exp(score - score.max())
        flat = np.full(len(score), 1.0 / len(score))
        uniform.append(flat)
        learned.append((1 - cfg["uniform"]) * scaled / scaled.sum() + cfg["uniform"] * flat)
    return {k: (learned if k.startswith("model") else uniform) for k in ARMS}


def distribution(arm, options, cfg, initial, current, archive):
    if arm not in ARMS:
        raise ValueError("Unknown search strategy")
    if not arm.endswith("_adapt") or not archive:
        return initial
    # Cross-entropy update on complete programs. All previous proposals remain eligible.
    elite = ranked(archive)[: cfg["elite"]]
    prev, anchor = cfg["previous_weight"], cfg["prior_weight"]
    distributions = []
    for j, (menu, start, last) in enumerate(zip(options, initial, current, strict=True)):
        freq = np.array([sum(move[j] == v for move in elite) for v in menu]) / len(elite)
        distributions.append(prev * last + anchor * start + (1 - prev - anchor) * freq)
    return distributions


def propose(options, probabilities, existing, width, key):
    """Use common random variates per round, with rejection of whole repeated programs."""
    if len(existing) + width > math.prod(map(len, options)):
        raise ValueError("More requests than distinct proposals")
    rng = np.random.default_rng(seed(key))
    out = []
    for _ in range(width * 128):
        move = tuple(
            int(rng.choice(menu, p=p)) for menu, p in zip(options, probabilities, strict=True)
        )
        if move not in existing and move not in out:
            out.append(move)
        if len(out) == width:
            return out
    raise ValueError("Sampling policy exhausted the rejection budget")


def ranked(values):
    return sorted(values, key=lambda k: (-values[k], k))


def optimizer(cfg, req, options, initial, trial_seed, evaluate):
    """Each arm sees just its own outcomes. The evaluator may reuse exact duplicates."""
    arms = tuple(initial)
    if not arms or not set(arms).issubset(ARMS):
        raise ValueError("Missing or unknown search strategy")
    archives = {k: {} for k in arms}
    current = dict(initial)
    history = []
    for rnd in range(cfg["rounds"]):
        draws = {}
        for k in arms:
            current[k] = distribution(k, options, cfg, initial[k], current[k], archives[k])
            draws[k] = propose(
                options,
                current[k],
                archives[k],
                cfg["width"],
                f"proposal/{req.window.pair}/{trial_seed}/{rnd}",
            )
        scores = evaluate("screen", rnd, draws)
        for k in arms:
            for p in draws[k]:
                archives[k][p] = scores[p]
        history.append(
            {
                k: dict(moves=[list(m) for m in draws[k]], best=max(archives[k].values()))
                for k in arms
            }
        )
    finalists = {k: ranked(x)[: cfg["keep"]] for k, x in archives.items()}
    scores = evaluate("refine", 0, finalists)
    decisions = {}
    for k, proposals in finalists.items():
        selection = {p: scores[p] for p in proposals}
        winner = ranked(selection)[0]
        decisions[k] = dict(
            program=list(winner),
            short=archives[k][winner],
            score=selection[winner],
            finalists=[dict(program=list(p), score=selection[p]) for p in proposals],
        )
    return dict(seed=trial_seed, rounds=history, selected=decisions)


def duty(req):
    return dict(load=req.load, pitch=req.pitch, goal=req.goal, support=req.support)


@dataclass
class Simulation:
    domain: space.Domain
    request: space.Request

    def trial(self, job):
        move, trial, length, dt = job
        return self.domain.measure((self.request, move, trial, length, dt))

    def batch(self, moves, suite, root, name, identity, pool):
        programs = sorted(set(map(tuple, moves)))
        cases = suite["trials"]
        todo = [(m, c, suite["pitches"], suite["dt"]) for m in programs for c in cases]
        if pool is None and not (root / name).is_file():
            raise ValueError(f"Missing simulation block {name}")
        results = tournament.execute(root, name, identity, todo, pool, self)
        tested = {}
        _, f = self.request.window.pair.split("-")
        for j, p in enumerate(programs):
            rows = results[j * len(cases) : (j + 1) * len(cases)]
            _, mount = self.domain.build(self.request.window, p)
            move = [p[0], p[1], mount.span, mount.axial, mount.clock]
            for condition, r in zip(cases, rows, strict=True):
                mount_report.verify_trial(
                    r, move, condition, suite, duty(self.request), follower_teeth=int(f[1:])
                )
            tested[p] = rows
        return tested


def selection(root, plan, sim, policy, prompt, identity, pool):
    cfg = settings(plan)
    req = sim.request
    choices = sim.domain.choices(req.window.pair)
    initial = priors(choices, policy, prompt, cfg)
    suite = {s: scenario(plan, req, s) for s in ("screen", "refine")}
    physical = {"screen": 0, "refine": 0}
    runs = []
    for trial_seed in plan["seeds"]:

        def run(stage, rnd, draws, trial_seed=trial_seed):
            moves = [m for proposals in draws.values() for m in proposals]
            rows = sim.batch(
                moves, suite[stage], root, f"{trial_seed}-{stage}-{rnd}.json", identity, pool
            )
            physical[stage] += sum(len(data) for data in rows.values())
            return {k: space.robustness(v) for k, v in rows.items()}

        result = optimizer(cfg, req, choices, initial, trial_seed, run)
        runs.append(result)
        if pool:
            print(
                req.window.pair,
                trial_seed,
                [(k, round(v["score"], 4)) for k, v in result["selected"].items()],
                flush=True,
            )
    single = policy.products(prompt, choices, 1)[0][0]["program"]
    programs = dict(center=list(space.CENTER), greedy=single, greedy_uncut=[0, 0, *single[2:]])
    for result in runs:
        for k, item in result["selected"].items():
            programs[f"{k}/{result['seed']}"] = item["program"]
        winner = result["selected"]["model_adapt"]["program"]
        programs[f"model_adapt_uncut/{result['seed']}"] = [0, 0, *winner[2:]]
    allowances = dict(
        screen=cfg["rounds"] * cfg["width"] * len(suite["screen"]["trials"]),
        refine=cfg["keep"] * len(suite["refine"]["trials"]),
    )
    return dict(
        identity=identity,
        runs=runs,
        programs=programs,
        search_conditions=suite,
        per_arm_seed=allowances,
        physical=physical,
    )


def run(plan, cfg_path, name, recordings, briefs, dest, domain, pool, mode):
    path = recordings / f"{name}.json"
    request = teachers.load(briefs / f"{name}.json")
    policy = replay.Recorded.open(path, "assembly", request)
    req = design.validate(request)
    reference = domain.measure((req, space.CENTER, {}, 2, 0.02))
    prompt = questions.prompt(req, reference)
    sim = Simulation(domain, req)
    base = dest / name
    lock = base / "locked.json"
    recipe = base / "recipe.json"
    if mode == "search" and lock.exists():
        raise FileExistsError("Search already locked")
    if mode == "test" and not lock.exists():
        raise ValueError("Search decisions must be locked before testing")
    if pool is not None:
        base.mkdir(parents=True, exist_ok=True)
    info = dict(
        version=plan["version"],
        name=name,
        request=request,
        prompt=prompt,
        plan_sha256=digest(cfg_path),
        recording_sha256=digest(path),
        model=policy.data["weights_sha256"],
        procedure=digest(Path(__file__)),
        observation=digest(Path(replay.__file__)),
        inputs=teachers.provenance(plan),
    )
    if pool is None and not recipe.exists():
        raise ValueError("Missing study recipe")
    tournament.save(recipe, info)
    choices = selection(
        base, plan, sim, policy, prompt, digest(recipe), pool if mode == "search" else None
    )
    if pool is None and not lock.exists():
        raise ValueError("Missing selection lock")
    tournament.save(lock, choices)
    if mode == "search":
        return
    suite = scenario(plan, req, "test")
    programs = choices["programs"]
    measurements = {}
    ordered = sorted(set(map(tuple, programs.values())))
    for i in range(0, len(ordered), 2):
        measurements.update(
            sim.batch(ordered[i : i + 2], suite, base, f"test-{i:03d}.json", digest(lock), pool)
        )
    final = dict(
        lock=digest(lock),
        suite=suite,
        tests=[dict(program=list(p), outcomes=outcomes) for p, outcomes in measurements.items()],
    )
    if pool is None and not (base / "results.json").exists():
        raise ValueError("Missing reported results")
    tournament.save(base / "results.json", final)
    print(req.window.pair, "complete", len(ordered), "distinct full-cycle finalists", flush=True)
    return info, choices, final


def study(plan_path, recordings, briefs, dest, workers, mode):
    plan = teachers.load(plan_path)
    settings(plan)
    names = plan["models"]
    if (
        not 1 <= workers <= 16
        or mode not in ("all", "search", "test", "audit")
        or not names
        or len(set(names)) != len(names)
        or any(not k or not k.replace("-", "").isalnum() for k in names)
    ):
        raise ValueError("Invalid experiment settings")
    domain = space.Domain()
    checkpoints = {
        teachers.load(recordings / (name + ".json"))["observations"]["weights_sha256"]
        for name in names
    }
    if len(checkpoints) != 1:
        raise ValueError("Study requires one selected adapter")
    if mode == "all":
        # Seal every decision before starting any full-cycle comparisons, including on restart.
        for name in names:
            if (dest / name / "locked.json").is_file():
                continue
            with ThreadPoolExecutor(workers) as pool:
                run(plan, plan_path, name, recordings, briefs, dest, domain, pool, "search")
        mode = "test"
    if mode == "audit":
        return {
            n: run(plan, plan_path, n, recordings, briefs, dest, domain, None, mode) for n in names
        }
    if mode == "test" and not all((dest / name / "locked.json").is_file() for name in names):
        raise ValueError("Lock every search before testing")
    with ThreadPoolExecutor(workers) as pool:
        for name in names:
            run(plan, plan_path, name, recordings, briefs, dest, domain, pool, mode)


CONTROLS = ("greedy", "greedy_uncut", "center")
DIFFERENCES = (
    ("model_adapt", "uniform_adapt"),
    ("model", "uniform"),
    ("model_adapt", "model"),
    ("uniform_adapt", "uniform"),
    ("model_adapt", "greedy"),
    ("model_adapt", "model_adapt_uncut"),
    ("greedy", "greedy_uncut"),
)


def metrics(outcomes):
    from nanollm.gears.mount_game import credit
    from nanollm.synthesis.outcomes import work

    energy = work(outcomes)
    return dict(
        utility=space.robustness(outcomes),
        delivered=sum(map(credit, outcomes)) / len(outcomes),
        passed=energy["passed"] / len(outcomes),
        finished=energy["states"].get("completed", 0) / len(outcomes),
    )


def summarize(records):
    """Weight the four fixed tasks equally and retain all mixed and negative results."""
    if not records:
        raise ValueError("Empty study")
    protocols = {info["plan_sha256"] for info, _, _ in records.values()}
    if len(protocols) != 1:
        raise ValueError("Inconsistent search conditions")
    study, blocks = {}, {}
    arms = (*ARMS, "model_adapt_uncut", *CONTROLS)
    for k, (info, lock, test) in records.items():
        rows = {tuple(entry["program"]): entry["outcomes"] for entry in test["tests"]}
        programs = lock["programs"]
        if (
            set(rows) != set(map(tuple, programs.values()))
            or len(rows) != len(test["tests"])
            or any(len(v) != len(test["suite"]["trials"]) for v in rows.values())
        ):
            raise ValueError("Missing or changed finalists")
        scores = {p: metrics(group) for p, group in rows.items()}
        seeds = [r["seed"] for r in lock["runs"]]
        per_seed = []
        for s in seeds:
            selected = {
                name: programs[name if name in CONTROLS else f"{name}/{s}"] for name in arms
            }
            per_seed.append({name: scores[tuple(prog)] for name, prog in selected.items()})
        fields = list(next(iter(scores.values())))
        means = {
            name: {metric: float(np.mean([v[name][metric] for v in per_seed])) for metric in fields}
            for name in arms
        }
        plate = []
        for p, outcomes in rows.items():
            kinds = test["suite"]["kinds"]
            plate.append(
                dict(
                    program=list(p),
                    codes=space.program_codes(p),
                    methods=[a for a, b in programs.items() if p == tuple(b)],
                    **scores[p],
                    by_condition={
                        kind: metrics(
                            [r for r, t in zip(outcomes, kinds, strict=True) if t == kind]
                        )
                        for kind in sorted(set(kinds))
                    },
                )
            )
        study[k] = dict(
            request=info["request"],
            adapter_sha256=info["model"],
            recording=info["recording_sha256"],
            search_hash=test["lock"],
            outcomes_hash=tournament.fingerprint(test["tests"]),
            allowance=lock["per_arm_seed"],
            physical=lock["physical"],
            seeds=seeds,
            test_cases=len(test["suite"]["trials"]),
            physical_tests=len(rows) * len(test["suite"]["trials"]),
            averages=means,
            designs=plate,
        )
        blocks[k] = per_seed

    def mean(a, m):
        return float(np.mean([task["averages"][a][m] for task in study.values()]))

    contrasts = {}
    for left, right in DIFFERENCES:
        group = {}
        for m in fields:
            diffs = {
                key: [v[left][m] - v[right][m] for v in block] for key, block in blocks.items()
            }
            group[m] = dict(
                difference=mean(left, m) - mean(right, m),
                by_request={k: float(np.mean(v)) for k, v in diffs.items()},
                paired_differences=diffs,
            )
        contrasts[left + "_vs_" + right] = group
    return dict(
        protocol=next(iter(protocols)),
        primary="model_adapt_vs_uniform_adapt",
        metric="utility",
        means={name: {m: mean(name, m) for m in fields} for name in arms},
        comparisons=contrasts,
        tasks=study,
    )
