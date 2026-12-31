"""Paired gains for proposals committed before the new alternatives were simulated."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import launch_results as reference
from . import neighbor_actions as m
from .fetch import digest

panel = m.panel
game = m.game
N = m.WIDTH
SEED = 260102732
SAMPLES = 10_000
GRADED = (*m.DESIGNERS, "best")
FAMILIES = (*m.FAMILIES, "alone")
ENSEMBLES = tuple(f"{family}-{phase}" for family in FAMILIES for phase in m.ARMS)


def contrast(left, right, *, interval=True):
    """Paired percentile interval. Draw whole requests, never individual starts or seeds."""
    a, b = np.asarray(left), np.asarray(right)
    if (
        a.ndim != 1
        or not len(a)
        or a.shape != b.shape
        or a.dtype.kind != "i"
        or b.dtype.kind != "i"
        or len(a) > N
        or any(x.max() > 128 or x.min() < -128 for x in (a, b))
    ):
        raise ValueError("Expected matched integer gains")
    d = a.astype(np.int64) - b.astype(np.int64)
    n = len(d)
    result = dict(
        requests=n,
        total=int(d.sum()),
        mean=float(d.mean()),
        wins=int((d > 0).sum()),
        ties=int((d == 0).sum()),
        losses=int((d < 0).sum()),
    )
    if not interval:
        return result
    if n < 2:
        raise ValueError("Need multiple independent requests")
    rng = np.random.default_rng(SEED)
    draws = np.concatenate(
        [d[rng.integers(0, n, size=(500, n))].sum(1) for _ in range(SAMPLES // 500)]
    )
    limits = np.percentile(draws, [2.5, 97.5], method="inverted_cdf") / n
    loo = (int(d.sum()) - d) / (n - 1)
    return dict(**result, paired95=limits.tolist(), omit_one=[float(loo.min()), float(loo.max())])


def paired(a, b, *, interval=True):
    """Compare the same two choices with and without keeping the original."""
    if len(a) != len(b):
        raise ValueError("Incomplete comparison")

    def values(k):
        return contrast([v[k] for v in a], [v[k] for v in b], interval=interval)

    return dict(
        fallback=values("gain"),
        committed=values("change"),
        identical=sum(v["action"] == w["action"] for v, w in zip(a, b, strict=True)),
    )


def entry(word, rows, actions):
    if (
        len(rows) != game.G
        or set(actions) != set(m.DESIGNERS)
        or any(type(x) is not int or not 0 <= x < game.ACTIONS for x in actions.values())
    ):
        raise ValueError("Incomplete submission or trial grid")
    options = game.edits(word)
    before = rows[0].passed
    delta = np.array([r.passed.bit_count() - before.bit_count() for r in rows[1:]], dtype=np.int64)
    teacher = game.teacher(rows)
    if delta[teacher] != delta.max():
        raise ValueError("Missed a possible improvement")
    results = {}
    for name, index in {**actions, "best": teacher}.items():
        value = reference.compare(before, rows[index + 1].passed)
        if value["change"] != delta[index]:
            raise ValueError("Different gain calculation")
        results[name] = dict(action=index, word=options[index + 1], **value)
    return dict(
        draft=word,
        initial=before.bit_count(),
        methods=results,
        best_ties=int((delta == delta.max()).sum()),
        beneficial=int((delta > 0).sum()),
        unchanged=int((delta == 0).sum()),
        uniform_change_sum=int(delta.sum()),
        uniform_gain_sum=int(np.maximum(0, delta).sum()),
    )


def testers(rows, test, logp):
    """A tester sees the original question and chooses one condition at the same time."""
    if set(test) != set(m.TESTERS):
        raise ValueError("Missing opponents")
    summary = {}
    for name in m.TESTERS:
        designer = name.replace("-tester-", "-league-")
        indices = np.asarray(test[name])
        prob = np.exp(logp[name])
        if (
            prob.shape != (len(rows), 8)
            or indices.dtype.kind != "i"
            or not np.array_equal(indices, prob.argmax(axis=1))
            or not np.allclose(prob.sum(1), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("Different condition distribution")
        delta = np.array([row["methods"][designer]["by_type"] for row in rows], dtype=np.int64)
        gain = np.maximum(0, delta.sum(1, keepdims=True))
        payoff = (2 * gain + np.clip(delta, -gain, gain)) / 8
        low = payoff.min(1)
        diverse = low < payoff.max(1)
        top = payoff[np.arange(len(indices)), indices]
        summary[name] = dict(
            choices=np.bincount(indices, minlength=8).tolist(),
            differing=int(diverse.sum()),
            worst_among_differing=int((diverse & (top == low)).sum()),
            chosen=float(top.mean()),
            worst=float(low.mean()),
            uniform=float(payoff.mean()),
            mixed=float((prob * payoff).sum(1).mean()),
        )
    return summary


def extract(rows, name):
    return [v["methods"][name] for v in rows]


def comparisons(rows):
    out = {}
    for left, right in m.PAIRINGS:
        out[left + "-minus-" + right] = paired(extract(rows, left), extract(rows, right))
    return out


def certainty(words, estimates, decisions):
    """How often could a bounded correction actually have changed the prior choice?"""
    scores = panel.model.Prior(panel.model.LOCAL, tuple(estimates["weights"]["neighbors"])).scores(
        words
    )
    n = len(scores)
    k = np.arange(n)
    if not np.array_equal(scores.argmax(1), decisions["neighbors"]):
        raise ValueError("Wrong prior choices")
    first = scores.argmax(1)
    margin = scores[k, first] - np.partition(scores, -2, axis=1)[:, -2]
    free = margin <= panel.model.SCALE
    outcomes = {}
    for name in (f"corrected-{x}" for x in m.ARMS):
        picked = decisions[name]
        if np.any(scores[k, first] - scores[k, picked] > panel.model.SCALE):
            raise ValueError("Choice outside the allowed range")
        outcomes[name] = int(np.sum(first != picked))
    return dict(
        free=int(free.sum()),
        fixed=int((~free).sum()),
        ties=int(np.sum(margin == 0)),
        median_margin=float(np.median(margin) / panel.model.SCALE),
        changed=outcomes,
    )


def evaluate(words, initial, answers, note, logp, estimates):
    if (
        len(set(words)) != N
        or len(words) != N
        or len(initial) != N
        or len(answers) != N
        or set(logp) != set(m.CASES)
        or note["words"] != game.stamp(words)
    ):
        raise ValueError("Need one complete panel in order")
    truth = []
    unique = set()
    for word, before, edits in zip(words, initial, answers, strict=True):
        if len(before) != 1 or len(edits) != game.ACTIONS:
            raise ValueError("Expected one report and all 48 changes")
        unique.update(game.edits(word))
        truth.append([*before, *edits])
    if len(unique) != N * game.G:
        raise ValueError("Repeated trial")
    cases = {}
    details = {}
    for mode in m.CASES:
        decisions = m.choices(note["picks"], mode)
        rows = [
            entry(word, truth[i], {k: v[i] for k, v in decisions.items()})
            for i, word in enumerate(words)
        ]
        controls = note["picks"]["cases"][mode]
        if set(logp[mode]) != set(m.TESTERS + m.MODELS):
            raise ValueError("Expected every designer and tester")
        for name in m.MODELS:
            lp = logp[mode][name]
            if (
                lp.shape != (N, game.ACTIONS)
                or not np.allclose(np.exp(lp).sum(1), 1, atol=1e-12, rtol=0)
                or not np.array_equal(lp.argmax(1), decisions[name])
            ):
                raise ValueError("Unexpected chosen action")
        methods = {k: reference.totals(rows, [k]) for k in GRADED}
        if any(
            v["accepted_new"] - v["accepted_losses"] != v["gain"]
            or sum(v["accepted_by_type"]) != v["gain"]
            for v in methods.values()
        ):
            raise ValueError("New and lost starts do not balance")
        cases[mode] = dict(
            methods=methods,
            seeds={
                k: reference.totals(rows, [f"{k}-{seed}" for seed in m.SEEDS]) for k in ENSEMBLES
            },
            comparisons=comparisons(rows),
            prior=certainty(words, estimates, decisions),
            testers=testers(rows, controls["testers"], logp[mode]),
        )
        details[mode] = rows
    rows = details["observed"]
    bulk = N * game.ACTIONS
    result = dict(
        drafts=N,
        trials=N * game.G,
        initial=sum(v["initial"] for v in rows),
        uniform=dict(
            edits=bulk,
            beneficial=sum(d["beneficial"] for d in rows),
            unchanged=sum(d["unchanged"] for d in rows),
            mean=sum(d["uniform_gain_sum"] for d in rows) / bulk,
            signed_mean=sum(d["uniform_change_sum"] for d in rows) / bulk,
        ),
        improvable=sum(r["methods"]["best"]["gain"] > 0 for r in rows),
        multiple_best=sum(r["best_ties"] > 1 for r in rows),
        identical_reports=sum(
            initial[i][0].passed == initial[(i + 1) % N][0].passed for i in range(N)
        ),
        cases=cases,
        feedback={
            k: paired(extract(rows, k), extract(details["swapped"], k))
            for k in ("base", "original-league", "corrected-league", "alone-league")
        },
    )
    return result, details


FIT = Path("reports/neighbor-fit.json")
OUT = Path("reports/neighbor-results.json")
DETAIL = OUT.with_name(OUT.name + ".gz")
SCORES = panel.PICKS.with_name(panel.PICKS.name + ".gz")
SCORE_LIMIT = 40_000_000
DETAIL_LIMIT = 16_000_000


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def archive(path, sha, limit):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > limit
        or digest(path) != sha
    ):
        raise ValueError("Changed archive or wrong path")
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversized measurement or prediction payload")
    data = json.loads(raw)
    if raw != encode(data):
        raise ValueError("Noncanonical payload")
    return data


def observations(split, plan, protocol, picks=None):
    if (
        split not in panel.OUT
        or (split == "alternatives") != bool(picks)
        or digest(panel.PLAN) != protocol
        or game.stamp(plan) != protocol
    ):
        raise ValueError("Wrong side of the prediction boundary")
    out = panel.OUT[split]
    doc = json.loads(out.read_bytes())
    if (
        doc["version"] != "neighbor-trials-1"
        or doc["rules"] != panel.PIN
        or doc["plan"] != protocol
        or doc["split"] != split
        or doc["proposals"] != picks
        or doc["measurement"] != digest(Path("src/nanollm/workshop/neighbor_trials.py"))
        or doc["reader"] != digest(Path(panel.__file__))
    ):
        raise ValueError("Different experiment or simulator")
    groups = archive(out.with_name(out.name + ".gz"), doc["archive"], panel.LIMIT)
    data = panel.rows(plan, split, groups)
    n = sum(len(q) for q in data)
    if (
        doc["drawings"] != n
        or doc["measurements"] != n * game.screen.N
        or doc["repeats"] != n * game.screen.N
        or doc["payload"] != game.stamp(groups)
    ):
        raise ValueError("Changed launch count or records")
    return doc, data


def submission(pin):
    """Replay only the submissions. This function never reads results of alternatives."""
    if not pin or panel.PICKS.is_symlink() or digest(panel.PICKS) != pin:
        raise ValueError("Provide the published submission digest")
    note = json.loads(panel.PICKS.read_bytes())
    plan = json.loads(panel.PLAN.read_bytes())
    protocol = digest(panel.PLAN)
    if (
        note["version"] != "neighbor-choices-1"
        or note["plan"] != protocol
        or note["development"] != digest(panel.DEV)
        or note["fit"] != digest(FIT)
        or note["reference"] != digest(Path("reports/launch-fit.json"))
        or note["observed"] != digest(panel.OUT["initial"])
        or plan["version"] != "neighbor-drawings-1"
        or plan["rules"] != panel.PIN
        or plan["seed"] != panel.SEED
        or note["rules"] != panel.PIN
        or set(note["runs"]) != set(m.CASES)
    ):
        raise ValueError("Changed fit or draft files")
    words = plan["drafts"]
    info, initial = observations("initial", plan, protocol)
    prompts = {k: panel.prompts(plan, initial, k == "swapped") for k in m.CASES}
    if (
        info["initial"] != sum(t[0].passed.bit_count() for t in initial)
        or prompts != note["prompts"]
        or info["prompts"] != {k: game.stamp(v) for k, v in prompts.items()}
    ):
        raise ValueError("Changed starting reports or prompts")
    for key, pair in note["runs"].items():
        if (
            len(pair) != 2
            or any(
                x["mode"] != key or x["plan"] != protocol or x["fit"] != note["fit"] for x in pair
            )
            or pair[0]["prefix"]["sha256"] != pair[1]["prefix"]["sha256"]
            or pair[0]["prefix"]["plan"] != pair[1]["prefix"]["plan"]
        ):
            raise ValueError("Incomplete inference repeat")
    _, _, table, _, _ = panel.replay()
    data = archive(SCORES, note["logits"], SCORE_LIMIT)
    estimates = json.loads(panel.DEV.read_bytes())
    logp = m.verify(note, words, estimates, table, data)
    return plan, initial, note, logp, estimates


def grade(pin, results):
    """Regrade the published archive with NumPy and SciPy. No simulator, GPU or checkpoint."""
    cfg = panel.settings()
    if (
        cfg["bootstrap"] != dict(draws=SAMPLES, seed=SEED, percentiles=[2.5, 97.5])
        or digest(panel.OUT["alternatives"]) != results
    ):
        raise ValueError("Different measurements or paired analysis")
    plan, initial, note, logp, estimates = submission(pin)
    _, answers = observations("alternatives", plan, note["plan"], pin)
    report, detail = evaluate(plan["drafts"], initial, answers, note, logp, estimates)
    raw = encode(detail)
    if len(raw) > DETAIL_LIMIT:
        raise ValueError("Unexpected details length")
    result = dict(
        version="neighbor-results-1",
        rules=panel.PIN,
        plan=note["plan"],
        picks=pin,
        measurements=results,
        observed=note["observed"],
        fit=note["fit"],
        development=note["development"],
        bootstrap=cfg["bootstrap"],
        algorithm=digest(Path(__file__)),
        decoder=digest(Path(m.__file__)),
        payload=hashlib.sha256(raw).hexdigest(),
        **report,
    )
    return result, raw
