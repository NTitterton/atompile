"""Matched proposal budgets and validation locks for the shared-idler study."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import softmax

from atompile.fetch import atomic_json, digest
from nanollm import replay
from nanollm.gears import parts
from nanollm.synthesis import questions, space

from . import dynamics as dyn

ARMS = ("uniform", "uniform_play", "model", "model_play")
HERE = Path(__file__).resolve().parent
PLAN = Path("configs/idler.json")
RUNS = Path("runs/idler")
BRIEFS = Path("examples/briefs")
RECORDINGS = Path("examples/recordings")
_WORKER = None


def load(path):
    return json.loads(path.read_bytes())


def checked(path, expected, create):
    if path.exists():
        if load(path) != expected:
            raise ValueError(f"Changed record at {path}")
    elif create:
        atomic_json(path, expected)
    else:
        raise FileNotFoundError(path)


def plan(path=PLAN):
    cfg = load(path)
    if (
        cfg["version"] != "idler-v1"
        or cfg["arms"] != list(ARMS)
        or tuple(cfg["reference"]) != dyn.CENTER
        or cfg["mechanism"] != "S8-S16-S16"
        or len(set(cfg["search"]["seeds"])) != len(cfg["search"]["seeds"])
        or set(cfg["test"]["starts"])
        & (set(cfg["search"]["starts"]) | set(cfg["selection"]["starts"]))
    ):
        raise ValueError("Invalid idler study")
    return cfg


def provenance():
    files = [
        HERE / "dynamics.py",
        HERE / "chain.c",
        HERE / "play.py",
        HERE.parent / "mechanics.py",
        HERE.parent / "replay.py",
        HERE.parent / "synthesis" / "space.py",
        HERE.parent / "synthesis" / "questions.py",
    ]
    files.extend(
        HERE.parent / "gears" / f
        for f in ("contact.c", "trajectory.c", "parts.py", "carve.py", "dynamics.py")
    )
    return {p.relative_to(HERE.parent).as_posix(): digest(p) for p in files}


def combine(left, right):
    """Disjoint logits become a tied-idler product over complete programs."""
    if len(left) != 5 or len(right) != 5 or not np.shape(left[1]) == np.shape(right[0]):
        raise ValueError("Incompatible pair menus")
    out = [left[0], np.asarray(left[1]) + np.asarray(right[0]), right[1], *left[2:], *right[2:]]
    if any(np.ndim(x) != 1 or not len(x) or not np.isfinite(x).all() for x in out):
        raise ValueError("Invalid joint logits")
    return [np.array(v, dtype=float) for v in out]


def model_prior(domain, cfg, recordings=RECORDINGS, briefs=BRIEFS):
    values, receipts = [], {}
    weights = set()
    for j, tag in enumerate(cfg["recordings"]):
        file = recordings / (tag + ".json")
        spec = load(briefs / (tag + ".json"))
        req = space.Request(
            space.Window(("S8-S16", "S16-S16")[j], dyn.CENTERS[j], 0, (900, -900)[j], 50),
            8,
            "delivery",
        )
        if replay.fingerprint(spec) != replay.fingerprint(req.record()):
            raise ValueError("Wrong idler request")
        policy = replay.Recorded.open(file, "assembly", spec)
        choices = domain.choices(req.window.pair)
        reference = domain.measure((req, space.CENTER, {}, 2, 0.02))
        prompt = questions.prompt(req, reference)
        fields = policy.validate(prompt, replay.groups(choices))
        values.append([f["logp"] for f in fields])
        weights.add((policy.data["weights_sha256"], policy.data["adapter_sha256"]))
        receipts[tag] = digest(file)
    if len(weights) != 1:
        raise ValueError("Mixed model recordings")
    scores = combine(*values)
    best = [menu[np.argmax(s)] for menu, s in zip(dyn.menus(domain), scores, strict=True)]
    return scores, dict(weights=list(weights.pop()), recordings=receipts, greedy=best)


def train_panel(p, rng):
    result = [dyn.Duty()]
    for cold in (False, True):
        result.append(
            disturb(
                p,
                rng,
                int(rng.choice(p["starts"])),
                int(rng.choice(p["load"])),
                int(rng.choice(p["pitch"])),
                cold,
            )
        )
    return result


def disturb(p, rng, start, load, pitch, cold):
    def draw(key):
        return round(float(rng.uniform(-p[key], p[key])), 6)

    return dyn.Duty(
        start=start,
        load=load,
        pitch=pitch,
        cold=cold,
        scale=round(1.0 + draw("width"), 6),
        dx1=draw("span"),
        dz1=draw("axial"),
        dx2=draw("span"),
        dz2=draw("axial"),
    )


def panel(p, stage):
    """Stratify by load, varying temperature protocol, starting teeth and pitch."""
    rng = np.random.default_rng(p["seed"])
    cases = [
        disturb(p, rng, s, load, p["pitch"][(i + g) % len(p["pitch"])], i % 4 == 3)
        for g, load in enumerate(p["load"])
        for i, s in enumerate(p["starts"])
    ]
    if stage == "qualify" or stage == "test":
        return cases
    if stage == "cycle":
        return [d for i, d in enumerate(cases) if i % 4 in (0, 3)]
    if stage in ("refine", "endurance"):
        return [d for i, d in enumerate(cases) if i % 8 in (1, 7)]
    raise ValueError("Unknown panel")


def utility(m):
    if m["admissible"]:
        return 0.45 + 0.55 * m["credit"]
    if m["status"] == "unseated":
        return -1.0
    if m["status"] != "completed":
        return -0.90
    if not m["accurate"]:
        return -0.8
    violation = (
        max(0.0, (0.68 - m["min_r_over_sigma"]) / 0.05)
        + max(0.0, m["peak_reaction_nn"] / 8.0 - 1.0)
        + max(0.0, m["peak_phase_teeth"] / 0.3 - 1.0)
        + max(0.0, max(abs(v - 1.0) for v in m["ratio_fractions"]) / 0.05 - 1.0)
    )
    return -0.1 - 0.6 * math.tanh(violation)


def quality(rows):
    values = [utility(r) for r in rows]
    return 0.5 * sum(values) / len(values) + 0.5 * min(values)


def ranking(program, rows):
    n = len(rows)
    return (
        -sum(r["credit"] for r in rows) / n,
        -sum(r["admissible"] for r in rows),
        -sum(map(utility, rows)) / n,
        tuple(program),
    )


def probabilities(scores, p):
    e = p["exploration"]
    return [(1 - e) * softmax(s) + e / len(s) for s in scores]


def draw(options, probs, random):
    sample = []
    for field, distribution, u in zip(options, probs, random, strict=True):
        idx = min(len(field) - 1, int(np.searchsorted(np.cumsum(distribution), u, side="right")))
        sample.append(int(field[idx]))
    return sample


def duel(left, right):
    margin = quality(left) - quality(right)
    return 0.5 * np.sign(margin) + 0.5 * math.tanh(2.0 * margin)


class Player:
    """Adam ascent on the current player's sampled payoff. Opponents stay frozen."""

    def __init__(self, options, prior, p):
        self.p = p
        self.options = options
        self.initial = [v / p["temperature"] for v in prior]
        if [len(v) for v in prior] != list(map(len, options)):
            raise ValueError("Changed prior dimensions")
        self.scores = [v.copy() for v in self.initial]
        self.first = [np.zeros_like(v) for v in prior]
        self.second = [np.zeros_like(v) for v in prior]
        self.snapshots = []

    def sample(self, rng):
        probs = probabilities(self.scores, self.p)
        self.snapshots.append(probs)
        indices = []
        proposals = []
        for _ in range(self.p["duels"]):
            past = int(rng.integers(len(self.snapshots)))
            opponent = len(self.snapshots) - 1 if rng.random() < 0.5 else past
            indices.append(opponent)
            noise = rng.random((2, len(probs)))
            proposals.append(draw(self.options, probs, noise[0]))
            proposals.append(draw(self.options, self.snapshots[opponent], noise[1]))
        return proposals, indices

    def update(self, left, payoffs):
        if len(left) != len(payoffs) or not len(self.snapshots):
            raise ValueError("Missing encounters")
        p = self.p
        beta, gamma = p["first_moment"], p["second_moment"]
        step = len(self.snapshots)
        for j, menu in enumerate(self.options):
            raw = softmax(self.scores[j])
            mixed = self.snapshots[-1][j]
            grad = np.zeros_like(raw)
            for move, score in zip(left, payoffs, strict=True):
                chosen = menu.index(move[j])
                # Differentiate the log of the actual exploration mixture.
                scale = score * (1 - p["exploration"]) * raw[chosen] / mixed[chosen]
                grad -= scale * raw
                grad[chosen] += scale
            grad /= len(payoffs)
            self.first[j] = beta * self.first[j] + (1 - beta) * grad
            self.second[j] = gamma * self.second[j] + (1 - gamma) * grad**2
            update = (self.first[j] / (1 - beta**step)) / (
                np.sqrt(self.second[j] / (1 - gamma**step)) + 1e-7
            )
            self.scores[j] += p["lr"] * update - p["decay"] * (self.scores[j] - self.initial[j])


def _init():
    global _WORKER
    _WORKER = space.Domain()


def _simulate(args):
    program, duty, pitches, dt = args
    train = dyn.build(_WORKER, program, duty)
    return dyn.simulate(train, pitches, dt)[0]


def workers(n):
    if not 1 <= n <= 16:
        raise ValueError("Use 1 to 16 CPU processes")
    return mp.get_context("spawn").Pool(n, initializer=_init)


def check_result(m, duty, protocol):
    status = m["status"]
    if status == "unseated":
        if (
            m.get("reason") not in ("no resolved stable equilibrium", "center collision")
            or m["steps"] != 0
            or m["admissible"]
            or m["accurate"]
            or m["credit"] != 0.0
        ):
            raise ValueError("Invalid unseated result")
        return
    total = duty.pitch * (protocol["pitches"] + 0.5 * duty.cold)
    n = math.ceil(total / protocol["dt"])
    if (
        status not in ("completed", "collision", "slipped")
        or not 1 <= m["steps"] <= n
        or not math.isclose(m["dt_ps"], total / n)
        or not math.isclose(m["elapsed_ps"], total / n * m["steps"])
        or len(m["reaction_peaks_nn"]) != 3
        or len(m["phase_peaks"]) != 3
        or m["peak_reaction_nn"] != max(m["reaction_peaks_nn"])
        or m["peak_phase_teeth"] != max(m["phase_peaks"])
        or any(abs(x) > 0.35 for x in m["seated_phases"])
    ):
        raise ValueError("Invalid coupled state")
    slipped = max(m["phase_peaks"][:2]) > 0.45
    reason = "slipped" if slipped else "collision" if m["min_r_over_sigma"] < 0.62 else "completed"
    if reason != status or (status == "completed" and m["steps"] != n):
        raise ValueError("Inconsistent termination")
    positive, net, useful, change = (
        m[k] for k in ("positive_work_ev", "net_work_ev", "load_work_ev", "delta_energy_ev")
    )
    error = net - useful - change
    fraction = abs(error) / max(positive, useful, abs(change), 1e-8)
    supply = positive + max(0.0, -change)
    delivery = useful / supply if supply > 1e-10 and status == "completed" else None
    valid = (
        delivery is not None and fraction <= 0.005 and 0 <= delivery <= 1.0 + 2 * fraction + 1e-8
    )
    okay = bool(
        valid
        and m["min_r_over_sigma"] >= 0.68
        and m["peak_phase_teeth"] <= 0.30
        and m["peak_reaction_nn"] <= duty.support
        and len(m["ratio_fractions"]) == 2
        and max(abs(v - 1.0) for v in m["ratio_fractions"]) <= 0.05
    )
    if (
        positive < 0
        or useful < 0
        or positive + 1e-7 < net
        or error != m["energy_error_ev"]
        or fraction != m["energy_error_fraction"]
        or delivery != m["delivery_fraction"]
        or valid != m["accurate"]
        or okay != m["admissible"]
        or m["credit"] != (min(delivery, 1.0) if okay else 0.0)
    ):
        raise ValueError("Inconsistent work or pass flag")


def trial(path, key, programs, cases, protocol, pool):
    definition = dict(
        key=key,
        programs=[list(x) for x in programs],
        cases=[asdict(case) for case in cases],
        dt=protocol["dt"],
        pitches=protocol["pitches"],
    )
    if not path.exists():
        if pool is None:
            raise FileNotFoundError(path)
        jobs = [
            (program, d, protocol["pitches"], protocol["dt"]) for program in programs for d in cases
        ]
        outputs = pool.map(_simulate, jobs, chunksize=1)
        rows = [outputs[i : i + len(cases)] for i in range(0, len(outputs), len(cases))]
        atomic_json(path, dict(definition=definition, rows=rows, sha256=replay.fingerprint(rows)))
    data = load(path)
    if (
        data["definition"] != definition
        or replay.fingerprint(data["rows"]) != data["sha256"]
        or len(data["rows"]) != len(programs)
    ):
        raise ValueError(f"Changed trial {path}")
    for row in data["rows"]:
        for duty, m in zip(cases, row, strict=True):
            check_result(m, duty, protocol)
    return data["rows"]


def grade(program, rows):
    return dict(
        program=list(program),
        passes=sum(m["admissible"] for m in rows),
        count=len(rows),
        credit=sum(r["credit"] for r in rows) / len(rows),
        utility=sum(map(utility, rows)) / len(rows),
    )


def rank_result(record):
    return -record["credit"], -record["passes"], -record["utility"], record["program"]


def episode(folder, cfg, arm, seed, options, prior, pool):
    """Replay training and two stages of qualification for one search seed."""
    p = cfg["search"]
    rng = np.random.default_rng(seed)
    player = Player(options, prior, p)
    archive = {}
    hashes = {}
    rounds = []
    for epoch in range(p["rounds"]):
        cases = train_panel(p, rng)
        proposals, opponents = player.sample(rng)
        path = folder / f"round-{epoch:02}.json"
        entries = trial(path, [arm, seed, epoch], proposals, cases, p, pool)
        hashes[path.name] = digest(path)
        payoffs = [float(duel(a, b)) for a, b in zip(entries[::2], entries[1::2], strict=True)]
        if arm.endswith("_play"):
            player.update(proposals[::2], payoffs)
        for candidate, row in zip(proposals, entries, strict=True):
            archive.setdefault(tuple(candidate), []).extend(row)
        rounds.append(
            dict(
                epoch=epoch,
                opponents=opponents,
                payoffs=payoffs,
                mean_credit=sum(sum(m["credit"] for m in row) for row in entries)
                / (len(entries) * len(cases)),
            )
        )
        if pool is not None:
            print(
                arm,
                seed,
                "round",
                epoch + 1,
                "credit",
                round(rounds[-1]["mean_credit"], 5),
                flush=True,
            )

    p = cfg["selection"]
    for stage, n in (("qualify", p["shortlist"]), ("cycle", p["finalists"])):
        programs = sorted(archive, key=lambda c: ranking(c, archive[c]))[:n]
        if len(programs) != n:
            raise ValueError("Too few distinct proposals for qualification")
        path = folder / (stage + ".json")
        results = trial(path, [arm, seed, stage], programs, panel(p, stage), p[stage], pool)
        hashes[path.name] = digest(path)
        archive = dict(zip(programs, results, strict=True))
    finalists = sorted([grade(cmd, row) for cmd, row in archive.items()], key=rank_result)
    result = dict(arm=arm, seed=seed, rounds=rounds, trials=hashes, finalists=finalists)
    checked(folder / "selection.json", result, pool is not None)
    if pool is not None:
        print(arm, seed, "selected", finalists[0], flush=True)
    return result


def fit(cfg, root, domain, arms, pool, recordings=RECORDINGS, briefs=BRIEFS):
    config = dict(plan=cfg, sources=provenance(), reference=digest(parts.REFERENCE))
    checked(root / "recipe.json", config, pool is not None)
    options = dyn.menus(domain)
    logits = None
    summary = {}
    for arm in arms:
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        if arm.startswith("model"):
            if logits is None:
                logits, receipt = model_prior(domain, cfg, recordings, briefs)
                checked(root / "predictions.json", receipt, pool is not None)
            prior = logits
        else:
            prior = [np.zeros(len(m)) for m in options]
        summary[arm] = []
        for seed in cfg["search"]["seeds"]:
            record = episode(root / arm / str(seed), cfg, arm, seed, options, prior, pool)
            summary[arm].append(record["finalists"][0])
    return summary


def lock(cfg, root, domain, create, recordings=RECORDINGS, briefs=BRIEFS):
    # Recompute every decision, even if all traces are already present.
    summary = fit(cfg, root, domain, ARMS, None, recordings, briefs)
    moves = {}
    representatives = {}
    files = {}
    for arm, proposals in summary.items():
        labels = []
        for seed, record in zip(cfg["search"]["seeds"], proposals, strict=True):
            key = f"{arm}-{seed}"
            labels.append(key)
            moves[key] = record["program"]
            files[key] = digest(root / arm / str(seed) / "selection.json")
        which = min(range(len(proposals)), key=lambda i: rank_result(proposals[i]))
        representatives[arm] = labels[which]
    m = moves[representatives["model_play"]]
    controls = dict(
        center=cfg["reference"],
        manual=cfg["manual"],
        model_greedy=load(root / "predictions.json")["greedy"],
        intact=[0, 0, 0] + m[3:],
    )
    moves.update(controls)
    record = dict(
        recipe=digest(root / "recipe.json"),
        predictions=digest(root / "predictions.json"),
        selection=files,
        validation=summary,
        programs=moves,
        subset=list(representatives.values()) + list(controls),
        representatives=representatives,
    )
    checked(root / "locked.json", record, create)
    return record


def evaluate(root, cfg, receipt, pool):
    result = {}
    p = cfg["test"]
    for stage in ("test", "refine", "endurance"):
        subset = receipt["programs"] if stage == "test" else receipt["subset"]
        cases = panel(p, stage)
        protocol = p["cycle" if stage == "test" else stage]
        result[stage] = {}
        for label in subset:
            program = receipt["programs"][label]
            file = root / "test" / stage / (label + ".json")
            entries = trial(
                file, [digest(root / "locked.json"), stage, label], [program], cases, protocol, pool
            )[0]
            result[stage][label] = entries
            if pool is not None:
                print(stage, label, grade(program, entries), flush=True)
    return result
