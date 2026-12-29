"""Read Rebuild decisions and regrade frozen machines without Torch or the simulator.

Installation indices are 0 for the draft and 1 to 6 for the replacements.
Deployment decisions come only from the screening games. Evaluation outcomes
can change the score but never replace a selected machine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import rebuild_game as game
from . import shim_results as paired

SEEDS = paired.SEEDS
MODES = ("observed", "swapped")
LEARNED = ("supervised", "direct", "league")
MODELS = ("base", *LEARNED)
PLAYERS = (*MODELS, *game.METHODS)
POLICIES = ("draft", *PLAYERS)
STAGES = ("screen", "test", "refine", "endurance")
KEYS = (
    ("base", None),
    *((policy, seed) for seed in SEEDS for policy in (*LEARNED, "tester")),
)
CONTROLS = tuple((name, None) for name in game.METHODS)
TABLES = (("games", "test"), ("decisions", "test"))
BOOTSTRAP = 2731602


def key(policy, seed):
    return policy if seed is None else f"{seed}-{policy}"


def coordinates():
    for variant in MODES:
        for policy, seed in KEYS + (CONTROLS if variant == "observed" else ()):
            yield variant, policy, seed


def associated(x):
    return tuple(x[k] for k in ("installation", "machines", "candidate", "prompt", "feedback"))


def validate_panels(groups):
    if set(groups) != set(STAGES):
        raise ValueError("Expected all screening and evaluation panels")
    for stage in STAGES:
        rows = groups[stage]
        if len(rows) != game.STAGES[stage]:
            raise ValueError("Wrong panel size")
        for i, row in enumerate(rows):
            game.validate(row, stage, i)
            if stage != "screen" and associated(row) != associated(groups["screen"][i]):
                raise ValueError("Changed deployment inputs")
    sites = groups["screen"]
    if len({tuple(q["installation"][k] for k in game.AXES) for q in sites}) != len(sites):
        raise ValueError("Duplicate test installation")


def base_scores(rec):
    policy = rec["policy"]
    if policy in game.METHODS:
        if rec["logits"] is not None:
            raise ValueError("Unexpected control logits")
        return None
    width = 14 if policy == "base" else 8 if policy == "tester" else 6
    raw = rec["logits"]
    z = np.asarray(raw, np.float32)
    if z.shape != (width,) or not np.isfinite(z).all() or z.tolist() != raw:
        raise ValueError("Missing or changed raw float32 scores")
    return z


def selection(rec, row, keep, base):
    """Read one action. Tester digit logits are differences taken in float32."""
    p, j = rec["policy"], rec["action"]
    tester = p == "tester"
    codes = "01234567" if tester else game.shim_game.CODES
    if (
        type(j) is not int
        or j not in range(len(codes))
        or rec["symbol"] != codes[j]
        or rec["role"] != ("tester" if tester else "designer")
        or rec["id"] != row["id"]
    ):
        raise ValueError("Unexpected recorded action")
    raw = base_scores(rec)
    kept = None if tester else int(keep[j])
    if (
        type(rec["retry"]) is not bool
        or not tester
        and (type(rec["installed"]) is not int or type(rec["candidate"]) is not int)
        or rec["installed"] != kept
        or rec["candidate"] != (None if tester else row["candidate"][kept])
        or rec["retry"] != (not all(row["feedback"]))
    ):
        raise ValueError("Choice not retained under the recorded screen")
    if raw is None:
        return None
    logits = (raw - base[6:] if tester else raw[:6]).astype(float)
    if not np.isfinite(logits).all() or int(logits.argmax()) != j:
        raise ValueError("Choice is inconsistent with recorded logits")
    e = np.exp(logits - logits.max())
    return e / e.sum()


@dataclass
class Decisions:
    proposed: dict
    installed: dict
    tester: dict
    retain: np.ndarray
    eligible: np.ndarray

    def picks(self, policy, variant="observed", *, proposal=False):
        """One row for a fixed rule, three for a learned policy."""
        if policy == "draft" and not proposal:
            return np.zeros((1, len(self.eligible)), dtype=int)
        terms = self.proposed if proposal else self.installed
        seeds = SEEDS if policy in (*LEARNED, "tester") else (None,)
        return np.stack([terms[variant, key(policy, s)] for s in seeds])


def read_decisions(screens, records):
    n = len(screens)
    ordered = {q["id"]: {} for q in screens}
    expected = set(coordinates())
    for d in records:
        k = d["variant"], d["policy"], d["seed"]
        items = ordered.get(d["id"])
        if items is None or k not in expected or k in items:
            raise ValueError("Unknown or duplicate player")
        items[k] = d
    if n < 1 or len(ordered) != n or any(set(items) != expected for items in ordered.values()):
        raise ValueError("Incomplete decision panel")
    keep = np.stack([game.retained(q) for q in screens])
    eligible = np.array([not all(r["feedback"]) for r in screens])
    actions = {}
    installed = {}
    tester = {v: np.zeros((len(SEEDS), n, 8), float) for v in MODES}
    for variant, p, s in coordinates():
        k = variant, key(p, s)
        actions[k] = np.zeros(n, dtype=int)
        if p != "tester":
            installed[k] = np.zeros(n, dtype=int)
    for i, row in enumerate(screens):
        items = ordered[row["id"]]
        unchanged = game.swap(row["feedback"]) == row["feedback"]
        bases = {v: base_scores(items[v, "base", None]) for v in MODES}
        for variant, p, s in coordinates():
            rec = items[variant, p, s]
            prob = selection(rec, row, keep[i], bases[variant])
            if (
                unchanged
                and variant == "swapped"
                and rec["logits"] != items["observed", p, s]["logits"]
            ):
                raise ValueError("Changed answer to an identical prompt")
            k = variant, key(p, s)
            actions[k][i] = rec["action"]
            if p == "tester":
                tester[variant][SEEDS.index(s), i] = prob
            else:
                installed[k][i] = rec["installed"]
    if np.any(actions["observed", "always_a"]) or len(set(actions["observed", "fixed"])) != 1:
        raise ValueError("Changed fixed alternatives")
    return Decisions(actions, installed, tester, keep, eligible)


def check_rules(training, screens, decisions):
    rules = game.Rules(training)
    if len(rules.ids) != len(game.SOURCES):
        raise ValueError("Incomplete training controls")
    computed = rules.controls((q["installation"], q["feedback"]) for q in screens)
    if any(decisions.picks(k, proposal=True).tolist() != [v] for k, v in computed.items()):
        raise ValueError("Recorded control disagrees with the training games")


def read(db, *, verify_controls=False):
    groups = {k: [] for k in STAGES}
    for row in paired.rows(db, "games", "test"):
        if row["stage"] not in groups:
            raise ValueError("Unexpected evaluation stage")
        groups[row["stage"]].append(row)
    validate_panels(groups)
    decisions = read_decisions(groups["screen"], paired.rows(db, "decisions", "test"))
    if verify_controls:
        check_rules(game.training(db.root, sha256=db.sha256), groups["screen"], decisions)
    return groups, decisions


def draw(n):
    return paired.bootstrap(n, BOOTSTRAP)


def diff(a, b, samples):
    """Pair seeds first. Each site contributes one number to the bootstrap."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not np.isfinite(x - y).all():
        raise ValueError("Unmatched score matrices")
    return paired.interval((x - y).mean(0), samples)


def take(values, indices):
    """Index a site-major physical table with a policy by site matrix."""
    if (
        indices.ndim != 2
        or indices.shape[1] < len(values)
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= values.shape[1]
    ):
        raise ValueError("Invalid installation indices")
    return values[np.arange(len(values)), indices[:, : len(values)]]


def counts(x):
    return x.sum(-1).astype(int).tolist()


def frequency(x, width):
    return [np.bincount(row, minlength=width).tolist() for row in x]


def chosen_values(panel, decisions):
    score = np.asarray([r["score"] for r in panel])
    return {name: take(score, decisions.picks(name)) for name in POLICIES}


def reassigned(proposals, eligible, table):
    """Exact expectation over permutations among active sites only."""
    if table.shape != (len(eligible), 6) or proposals.shape[1] != len(eligible):
        raise ValueError("Wrong number of eligible sites")
    if not eligible.any():
        return np.tile(table[:, 0], (len(proposals), 1))
    p = np.array(frequency(proposals[:, eligible], 6), float) / eligible.sum()
    expected = (table[None, :, :] * p[:, None, :]).sum(-1)
    expected[:, ~eligible] = table[~eligible, 0]
    return expected


def changed(a, b, eligible):
    delta = a != b
    return dict(
        per_seed=counts(delta),
        eligible=counts(delta[:, eligible]),
        sites=int(delta.any(0).sum()),
        eligible_sites=int(delta.any(0)[eligible].sum()),
    )


def game_value(passed, decisions):
    n = len(passed)
    bits = take(passed, decisions.picks("league"))
    q = decisions.tester["observed"][:, :n]
    fail = ~bits
    top = decisions.picks("tester", proposal=True)[:, :n]
    return dict(
        choices=frequency(top, 8),
        mean_mass=q.mean((0, 1)).tolist(),
        greedy_failure=float(np.take_along_axis(fail, top[..., None], axis=2).mean()),
        expected_failure=float((q * fail).sum(-1).mean()),
        uniform_failure=float(fail.mean()),
        seven_failure=float(fail[:, :, 7].mean()),
        swapped_choices=changed(
            top, decisions.picks("tester", "swapped", proposal=True)[:, :n], decisions.eligible[:n]
        ),
    )


def group_metrics(scores, wins, idx, baseline):
    return dict(
        installed=frequency(idx, 7),
        switched=counts(idx > 0),
        score=float(scores.mean()),
        per_seed_score=scores.mean(1).tolist(),
        all_eight=counts(scores == 1),
        fraction_all=float((scores == 1).mean()),
        speed=counts(wins[:, :, :4].sum(2)),
        torque=counts(wins[:, :, 4:].sum(2)),
        by_start=wins.mean((0, 1)).tolist(),
        improved=counts(scores > baseline),
        regressed=counts(scores < baseline),
        equal_after_switch=counts((idx > 0) & (scores == baseline)),
        gained=counts((scores == 1) & (baseline < 1)),
        lost=counts((scores < 1) & (baseline == 1)),
    )


def panel(rows, decisions):
    """Score every deployment, the fixed menus, two upper bounds and the changed inputs."""
    n = len(rows)
    samples = draw(n)
    passed = np.asarray([r["passed"] for r in rows], bool)
    scores = np.asarray([r["score"] for r in rows], float)
    choice = chosen_values(rows, decisions)
    complete = {k: v == 1 for k, v in choice.items()}
    draft = choice["draft"]
    eligible = decisions.eligible[:n]
    indices = np.arange(n)[:, None]
    keep = decisions.retain[:n]
    retries = scores[indices, keep]
    physical = np.asarray([r["candidate"] for r in rows])
    summary = {}
    feedback = {}
    for role in POLICIES:
        x = choice[role]
        idx = decisions.picks(role)[:, :n]
        metrics = summary[role] = group_metrics(x, take(passed, idx), idx, draft)
        if role == "draft":
            continue
        a = decisions.picks(role, proposal=True)[:, :n]
        metrics.update(
            proposed=frequency(a[:, eligible], 6),
            gain=diff(x, draft, samples),
            all_eight_gain=diff(x == 1, draft == 1, samples),
        )
        if role not in MODELS:
            continue
        b = decisions.picks(role, "swapped", proposal=True)[:, :n]
        kept = decisions.picks(role, "swapped")[:, :n]
        altered = take(scores, kept)
        reassignment = reassigned(a, eligible, retries)
        feedback[role] = dict(
            different_proposals=changed(a, b, eligible),
            different_proposed_machines=changed(
                take(physical, a + 1), take(physical, b + 1), eligible
            ),
            different_deployments=changed(take(physical, idx), take(physical, kept), eligible),
            swapped_score=float(altered.mean()),
            swapped_complete=counts(altered == 1),
            observed_minus_swapped=diff(x, altered, samples),
            observed_minus_swapped_all=diff(x == 1, altered == 1, samples),
            reassigned_score=float(reassignment.mean()),
            observed_minus_reassigned=float((x - reassignment).mean()),
        )
    random = retries.mean(1)[None, :]
    random_pass = (retries == 1).mean(1)[None, :]
    choice["uniform"] = random
    complete["uniform"] = random_pass
    differences = {}
    for a, b in [("league", k) for k in choice if k != "league"] + [
        ("direct", "supervised"),
        ("feedback", "neighbors"),
        ("base", "fixed"),
        ("fixed", "always_a"),
    ]:
        differences[f"{a}-{b}"] = dict(
            score=diff(choice[a], choice[b], samples),
            complete=diff(complete[a], complete[b], samples),
        )
    cuts = {}
    for i, j in ((4, 3), (6, 5)):
        # Both axes and the H16 follower stay fixed in these comparisons.
        a, b = scores[:, i], scores[:, j]
        cuts[f"{game.MOVES[i]}-{game.MOVES[j]}"] = dict(
            score=diff(a[None, :], b[None, :], samples),
            complete=diff(a[None, :] == 1, b[None, :] == 1, samples),
            better=int((a > b).sum()),
            worse=int((a < b).sum()),
            same=int((a == b).sum()),
            start_pass_delta=(passed[:, i].astype(float) - passed[:, j].astype(float))
            .mean(0)
            .tolist(),
        )
    return dict(
        sites=n,
        retries=int(eligible.sum()),
        policy_starts=8 * (n + int(eligible.sum())),
        distinct_starts=sum(8 * len(set(q["candidate"])) for q in rows),
        policies=summary,
        differences=differences,
        feedback=feedback,
        swapped_inputs=sum(game.swap(q["feedback"]) != q["feedback"] for q in rows),
        raw_machines=dict(score=scores.mean(0).tolist(), complete=counts((scores == 1).T)),
        offer_by_letter=dict(score=retries.mean(0).tolist(), complete=counts((retries == 1).T)),
        uniform=dict(score=float(random.mean()), fraction_all=float(random_pass.mean())),
        hindsight=dict(
            best_score=float(scores.max(1).mean()),
            best_complete=int((scores == 1).any(1).sum()),
            best_allowed_score=float(retries.max(1).mean()),
            best_allowed_complete=int((retries == 1).any(1).sum()),
        ),
        cuts=cuts,
        tester=game_value(passed, decisions),
    )


def compare(before, after, decisions):
    """Match the exact same selected machines at both settings, including ties."""
    n = len(after)
    if n > len(before) or any(
        associated(a) != associated(b) for a, b in zip(before[:n], after, strict=True)
    ):
        raise ValueError("Inconsistent matched subset")
    samples = draw(n)
    a, b = chosen_values(before[:n], decisions), chosen_values(after, decisions)
    out = {}
    for left, right in [("league", k) for k in POLICIES if k != "league"] + [
        (k, "draft") for k in PLAYERS if k != "league"
    ]:
        earlier = a[left] - a[right]
        later = b[left] - b[right]
        v = dict(
            before=diff(a[left], a[right], samples),
            after=diff(b[left], b[right], samples),
            shift=diff(later, earlier, samples),
        )
        out[f"{left}-{right}"] = v
    return dict(sites=n, paired=out)


def report(panels, decisions):
    results = {k: panel(panels[k], decisions) for k in STAGES}
    pairs = (("screen", "test"), ("test", "refine"), ("test", "endurance"))
    repeats = {f"{a}-{b}": compare(panels[a], panels[b], decisions) for a, b in pairs}
    primary = results["test"]["differences"]["league-supervised"]["score"]
    return dict(primary=primary, panels=results, matched=repeats)
