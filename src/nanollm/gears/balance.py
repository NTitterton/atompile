"""Search two parallel tracks for a mounting that can drive either way.

The self-play agent learns five categorical distributions with the teeth fixed.
Only whole-atom measurements in balance_trials are used to qualify or test.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import backdrive as b
from . import response as f
from . import reversing, surrogate
from .tournament import fingerprint, save, version

PLAN = Path("configs/track-balance.json")
REPORT = Path("reports/track-balance.json")
ORIGINAL = "original"


def menu(cfg):
    g = cfg["grid"]
    if (
        tuple(g["spans"]) != f.SPACING
        or tuple(g["axial"]) != f.OFFSETS
        or reversing.read(Path(cfg["parent"]))["parallel"] != asdict(f.BASE)
    ):
        raise ValueError("Different field grid or incumbent")
    return tuple(
        map(
            tuple,
            (g["spans"], g["axial"], g["axial"], g["stagger_sixteenths"], g["trim_sixty_fourths"]),
        )
    )


def parameters(move, actions):
    if len(move) != 5 or any(
        type(i) is not int or not 0 <= i < len(axis) for i, axis in zip(move, actions, strict=True)
    ):
        raise ValueError("Illegal two-track action")
    span, lower, upper, stagger, trim = (axis[i] for i, axis in zip(move, actions, strict=True))
    return b.Program(53, 59, span, lower, 0, stagger / 16, trim / 64, upper)


def trials(case, cfg):
    duty = cfg["condition"]
    for sign in (-1, 1):
        for_mini = b.Trial(
            "S16",
            sign * case["load"],
            case["pitch"],
            support=duty["support_nn"],
            start=case["start"],
            ds=case.get("ds", 0.0),
            dz=case.get("dz", 0.0),
            scale=case.get("scale", 1.0),
            cold=case.get("mode") == "rest",
            dt=duty["step_ps"] / (2 if case.get("mode") == "half" else 1),
            pitches=duty["pitches"],
        )
        yield for_mini
        yield for_mini.swap()


def recipe(cfg):
    methods = [
        Path(__file__),
        Path(b.__file__),
        Path(reversing.__file__),
        Path(surrogate.__file__),
        Path(surrogate.__file__).with_suffix(".c"),
        surrogate.LIBRARY,
    ]
    return dict(
        settings=cfg,
        fields=f.receipt(),
        build=version(cfg["version"]),
        methods={p.name: digest(p) for p in methods},
        programs=math.prod(map(len, menu(cfg))),
        incumbent=asdict(f.BASE),
    )


def benefit(m, support):
    """Smooth screening preferences. Extra margins reflect interpolation error."""
    if m["status"] != "completed":
        return -1 + 0.20 * m["completion"]
    if m["energy_error_fraction"] > 0.005 or not 0 <= m["delivery_fraction"] <= 1.01:
        return -0.8
    clearance = m["min_r_over_sigma"]
    pressure = m["peak_reaction_nn"] / support
    ratio = abs(m["ratio_fraction"] - 1)
    phase = m["peak_phase_teeth"]
    penalty = (
        max(0, 0.69 - clearance) / 0.05
        + max(0, pressure - 0.95)
        + max(0, ratio / 0.05 - 1)
        + max(0, phase / 0.3 - 1)
    )
    work = min(m["delivery_fraction"], 1.0)
    reserve = min(1, max(0, (clearance - 0.68) * 10))
    return (
        (0.8 * work + 0.1 * reserve + 0.1 / (1 + pressure))
        if penalty == 0
        else -0.2 - 0.5 * math.tanh(penalty) + 0.15 * work
    )


def outcome(machine, cases, model, settings):
    v = [benefit(model.screen(machine, t, settings["substeps"]), t.support) for t in cases]
    return 0.5 * min(v) + 0.5 * math.fsum(v) / len(v)


def actions(rng, settings):
    return dict(
        load=int(rng.choice(settings["loads"])),
        pitch=int(rng.choice(settings["pitch"])),
        start=int(rng.choice(settings["starts"])),
    )


def softmax(vector):
    weights = np.exp(vector - vector.max())
    return weights / weights.sum()


def sample(probabilities, uniforms, epsilon):
    # An exploratory action is uniform in each field independently.
    return tuple(
        int(
            np.searchsorted(((1 - epsilon) * p + epsilon / len(p)).cumsum(), u, side="right").clip(
                0, len(p) - 1
            )
        )
        for p, u in zip(probabilities, uniforms, strict=True)
    )


def gradient(picks, rewards, p, epsilon):
    # Derivative of log((1-eps) softmax_i + eps/K). Treat each rival as fixed.
    c = np.bincount(picks, weights=rewards, minlength=len(p)) / len(rewards)
    scaled = c * ((1 - epsilon) * p / ((1 - epsilon) * p + epsilon / len(p)))
    return scaled - p * scaled.sum()


def ascend(policy, first, second, log, step, s):
    a, c = s["beta1"], s["beta2"]
    wins = np.array([r["payoff"] for r in log])
    moves = np.array([r["left"] for r in log])
    for j, v in enumerate(policy):
        g = gradient(moves[:, j], wins, softmax(v), s["exploration"])
        first[j] = a * first[j] + (1 - a) * g
        second[j] = c * second[j] + (1 - c) * g**2
        v += (
            s["learning_rate"]
            * (first[j] / (1 - a**step))
            / (np.sqrt(second[j] / (1 - c**step)) + 1e-8)
        )
        v -= v.mean()


def training(cfg, seed, arm, model):
    s = cfg["search"]
    axes = menu(cfg)
    rng = np.random.default_rng(seed)
    policy = [np.zeros(len(d)) for d in axes]
    first = [np.zeros_like(v) for v in policy]
    second = [np.zeros_like(v) for v in policy]
    snapshots = []
    history = []
    visits = defaultdict(list)
    for epoch in range(s["rounds"]):
        current = [softmax(x) for x in policy]
        snapshots.append(current)
        log = []
        for _ in range(s["duels"]):
            other = epoch if rng.random() < 0.5 else int(rng.integers(len(snapshots)))
            case = actions(rng, s)
            games = list(trials(case, cfg))
            left = sample(current, rng.random(5), s["exploration"])
            right = sample(snapshots[other], rng.random(5), s["exploration"])
            scores = []
            for move in (left, right):
                value = outcome(parameters(move, axes), games, model, s)
                visits[move].append(value)
                scores.append(value)
            log.append(
                dict(
                    opponent=other,
                    case=case,
                    left=list(left),
                    right=list(right),
                    scores=scores,
                    payoff=math.tanh(2 * (scores[0] - scores[1])),
                )
            )
        if arm == "league":
            ascend(policy, first, second, log, epoch + 1, s)
        elif arm != "uniform":
            raise ValueError("Unknown training arm")
        history.append(log)
    ranked = sorted(visits, key=lambda x: (-math.fsum(visits[x]) / len(visits[x]), x))
    if len(ranked) < s["shortlist"]:
        raise ValueError("Insufficient distinct programs")
    return dict(
        seed=seed,
        arm=arm,
        visits=len(visits),
        history=history,
        final_policy=[softmax(x).tolist() for x in policy],
        shortlisted=[list(a) for a in ranked[: s["shortlist"]]],
    )


def rank(cfg, game, model):
    axes = menu(cfg)
    s = cfg["search"]
    rng = np.random.default_rng(s["crossover_seed"])
    if not 0 < s["crossover"] <= math.prod(len(s[k]) for k in ("loads", "pitch", "starts")):
        raise ValueError("Too many crossover duties")
    cases = []
    while len(cases) < s["crossover"]:
        case = actions(rng, s)
        if case not in cases:
            cases.append(case)
    panel = [list(trials(case, cfg)) for case in cases]
    measures = []
    for move in game["shortlisted"]:
        machine = parameters(move, axes)
        performance = [outcome(machine, c, model, s) for c in panel]
        measures.append(
            dict(move=move, values=performance, mean=math.fsum(performance) / len(performance))
        )
    measures.sort(key=lambda r: (-r["mean"], r["move"]))
    return dict(
        cases=cases,
        measurements=measures,
        finalists=[r["move"] for r in measures[: s["finalists"]]],
    )


def calibration(cfg, model):
    result = {}
    for load in (-450, 450):
        spec = b.Trial("S16", load, 50)
        for t in (spec, spec.swap()):
            m = reversing.simulate(f.BASE, t, False)
            reversing.check(f.BASE, t, m)
            estimate = model.screen(f.BASE, t, cfg["search"]["substeps"])
            result[f"{t.input}/{t.load:g}"] = dict(
                direct={
                    k: m[k]
                    for k in (
                        "status",
                        "min_r_over_sigma",
                        "peak_reaction_nn",
                        "delivery_fraction",
                        "admissible",
                    )
                },
                approximate=estimate,
            )
    return result


def learn(root, cfg, *, verify=False):
    folder = root / "search"
    folder.mkdir(parents=True, exist_ok=True)
    expected = recipe(cfg)
    if verify and not (folder / "locked.json").is_file():
        raise FileNotFoundError("Missing search lock")
    save(folder / "setup.json", expected)
    model = surrogate.Fields.load(root / "fields")
    calibration_path = folder / "check.json"
    if verify and not calibration_path.is_file():
        raise FileNotFoundError(calibration_path)
    if not calibration_path.exists() or verify:
        save(calibration_path, calibration(cfg, model))
    games = {}
    summaries = {}
    for seed in cfg["search"]["seeds"]:
        for arm in cfg["search"]["arms"]:
            name = f"{arm}-{seed}"
            path = folder / (name + ".json")
            if verify or not path.is_file():
                if verify and not path.is_file():
                    raise FileNotFoundError(path)
                game = training(cfg, seed, arm, model)
                game["crossover"] = rank(cfg, game, model)
                save(path, game)
            g = f.read(path)
            games[name] = digest(path)
            summaries[name] = dict(distinct=g["visits"], finalists=g["crossover"]["finalists"])
            print(name, summaries[name]["distinct"], summaries[name]["finalists"][0], flush=True)
    save(
        folder / "locked.json",
        dict(
            experiment=fingerprint(expected),
            calibration=digest(calibration_path),
            games=games,
            results=summaries,
        ),
    )
