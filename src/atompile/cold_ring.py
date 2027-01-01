"""Search for better starts from rest at the original fixed speed and torque limits."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from pathlib import Path

from . import ring_fit as f
from .fetch import digest

c, s, g = f.cuts, f.s, f.g
PLAN = Path("reports/cold-ring-choices.json")
SELECTION = Path("reports/cold-ring-screen.json")
TAPE = SELECTION.with_name(SELECTION.name + ".gz")
SEED = 270101925
INITIAL = 2048
ROUNDS = 16
N = 128
KEEP = 64
REFINE = 16
TRIALS = INITIAL + N * ROUNDS
LIMIT = 4_000_000
COLD = s.TYPES[6] | s.TYPES[7]


def settings():
    cfg = f.settings()
    menu = cfg["screen"]
    fine = cfg["refinement"]
    if (
        menu["step_fs"] != 20
        or menu["ranked"] != INITIAL
        or menu["adaptive_rounds"] != ROUNDS
        or menu["width"] != N
        or menu["seed"] != SEED
        or fine["keep"] != KEEP
        or fine["step_fs"] != [5, 1.25]
        or c.WIDTH["refine"] != REFINE
        or c.WIDTH["screen"] != N
        or KEEP % REFINE
        or INITIAL % N
    ):
        raise ValueError("Changed cold ring budget")
    return cfg


def cycle(w):
    return min(g.spins(w))


def rank(arm, model, past, blocked, total=INITIAL):
    """Each ratio contributes the same number of new rotation classes."""
    ratios = f.WEIGHTS[arm]
    if type(total) is not int or not 1 <= total <= INITIAL or total % len(ratios):
        raise ValueError("Use equal-sized ranked lists")
    streams = {k: enumerate(f.weighted(model, k).ranked(), 1) for k in ratios}
    reject = Counter(balance=0, history=0, repeat=0)
    chosen = set()
    rows = []
    last = {}
    for j in range(total):
        k = ratios[j % len(ratios)]
        for idx, (score, w) in streams[k]:
            if idx > 200_000:
                raise ValueError("No eligible ring near the predicted leaders")
            group = cycle(w)
            if s.number(w) in blocked:
                reject["balance"] += 1
            elif group in past:
                reject["history"] += 1
            elif group in chosen:
                reject["repeat"] += 1
            else:
                chosen.add(group)
                rows.append([w, k, idx, score])
                last[str(k)] = idx
                break
        else:
            raise ValueError("No eligible drawing")
    if sum(reject.values()) + len(rows) != sum(last.values()):
        raise ValueError("Did not account for every inspected drawing")
    return dict(rows=rows, rejected=dict(reject), last=last)


def cross(a, b):
    """All binary inheritance patterns, removing identical sites before enumeration."""
    s.number(a)
    s.number(b)
    return [
        "".join(row)
        for row in itertools.product(*[sorted({x, y}) for x, y in zip(a, b, strict=True)])
    ]


def plan(report, pin, past, blocked):
    cfg = settings()
    if (
        len(past) != cfg["groups"]
        or len(blocked) != cfg["unbalanced"]
        or g.stamp(sorted(past)) != cfg["excluded_sha256"]
        or report["study"] != f.PIN
        or report["count"] != f.TOTAL
        or report["reader"] != digest(Path(f.__file__))
        or cycle(f.PREVIOUS) not in past
        or not all(cycle(w) in past for w in report["leaders"])
    ):
        raise ValueError("Changed exclusions or training bank")
    pools = {k: rank(k, report["fit"], past, blocked) for k in f.ARMS}
    first, second = ({w for w, *_ in pools[k]["rows"]} for k in f.ARMS)
    hybrid = cross(f.PREVIOUS, report["donor"])
    if len(hybrid) != 512:
        raise ValueError("Different donors for the inheritance test")
    return dict(
        version="cold-ring-choices-1",
        fit=pin,
        protocol=f.PIN,
        reader=digest(Path(__file__)),
        history=cfg["excluded_sha256"],
        unbalanced=g.stamp(sorted(blocked)),
        count=TRIALS,
        initial=INITIAL,
        arms=pools,
        common=len(first & second),
        same_orbit=len({cycle(w) for w in first} & {cycle(w) for w in second}),
        leaders=sorted(report["leaders"]),
        donor=report["donor"],
        hybrids=len(hybrid),
    )


def parents(pool, arm):
    """Prefer many passes. Keep complementary cold-start successes for the second parent."""
    if not pool or arm not in f.ARMS or any(len(v) != 1 for v in pool.values()):
        raise ValueError("Use one complete initial measurement per parent")
    masks = {w: v[0].passed for w, v in pool.items()}
    reserve = {w: v[0].reserve.bit_count() for w, v in pool.items()}

    def priority(w):
        return (-masks[w].bit_count(), -reserve[w], w)

    best = sorted(pool, key=priority)[:24]
    if arm == "equal":
        return best, best
    missing = COLD & ~masks[best[0]]
    by_cold = sorted(pool, key=lambda w: (-(masks[w] & COLD).bit_count(), priority(w)))
    by_gaps = sorted(pool, key=lambda w: (-(masks[w] & missing).bit_count(), priority(w)))
    return best, list(dict.fromkeys(by_cold[:16] + by_gaps[:12]))


def proposals(left, right, rng, arm, champions, step):
    """Fixed single edits around good wheels followed by multi-site exploration."""
    leading = ([f.PREVIOUS] if step == 0 or arm == "cold" and step == 4 else []) + left
    single = list(dict.fromkeys(leading[:8] + right[:8]))
    for w in single:
        for child in g.edits(w)[1:]:
            yield [child, "one", w]
    for _ in range(25000):
        a = rng.choice([f.PREVIOUS] + left)
        b = rng.choice(right + champions)
        if rng.randrange(2):
            start = rng.randrange(16)
            length = rng.randrange(1, 16)
            w = "".join(b[i] if (i - start) % 16 < length else a[i] for i in range(16))
            record = ["arc", a, b, start, length]
            changes = rng.randrange(3)
        else:
            w = a
            record = ["mutate", a]
            changes = rng.randrange(1, 4)
        sites = rng.sample(range(16), changes)
        for site in sites:
            digit = str((int(w[site]) + 1 + rng.randrange(3)) % 4)
            w = w[:site] + digit + w[site + 1 :]
            record.append([site, digit])
        yield [w, *record]


def generation(study, arm, past, blocked, pool, step):
    if (
        arm not in f.ARMS
        or type(step) is not int
        or not 0 <= step < ROUNDS
        or len(pool) != INITIAL + N * step
    ):
        raise ValueError("Wrong generation or number of trials")
    used = {cycle(w) for w in pool}
    if len(used) != len(pool) or not used.isdisjoint(past):
        raise ValueError("Overlapping drawings")
    rng = random.Random(SEED + step)
    cold = arm == "cold"
    leaders = study["leaders"] if cold else []
    rows = []

    def accept(item):
        w = item[0]
        key = cycle(w)
        if key in used or key in past or s.number(w) in blocked:
            return
        used.add(key)
        rows.append(item)

    if cold and step < 4:
        for w in cross(f.PREVIOUS, study["donor"]):
            accept([w, "inherit", f.PREVIOUS, study["donor"]])
            if len(rows) == N:
                return rows

    left, right = parents(pool, arm)
    singles = 0
    for item in proposals(left, right, rng, arm, leaders, step):
        if item[1] == "one" and singles >= 48:
            continue
        k = len(rows)
        accept(item)
        if len(rows) > k and item[1] == "one":
            singles += 1
        if len(rows) == N:
            return rows
    raise ValueError("Unable to generate a full generation")


def initial(study, arm):
    rows = study["arms"][arm]["rows"]
    names = [row[0] for row in rows]
    if len(names) != INITIAL or len(set(names)) != len(names):
        raise ValueError("Changed first round")
    return names


def select(pool):
    if len(pool) != TRIALS or any(len(group) != 1 for group in pool.values()):
        raise ValueError("Expected all screens")
    return s.order(pool)["joint"][:KEEP]


def metrics(pool):
    summary = c.summarize(pool)
    masks = []
    for values in pool.values():
        mask = values[-1].passed
        if len(values) > 1:
            mask &= values[-2].passed
        masks.append(mask)
    summary["above_previous"] = sum(m.bit_count() > f.THRESHOLD for m in masks)
    summary["cold_max"] = max((m & COLD).bit_count() for m in masks)
    summary["cold_histogram"] = sorted(
        [k, v] for k, v in Counter((m & COLD).bit_count() for m in masks).items()
    )
    winner = masks[list(pool).index(summary["winner"])]
    summary["starts"] = [(winner & mask).bit_count() for mask in s.TYPES]
    return summary


def compare(study, past, blocked, data):
    if set(data) != set(f.ARMS):
        raise ValueError("Both arms required")
    reports = {}
    proposals = {}
    seen = {}
    for arm in f.ARMS:
        saved = data[arm]
        if (
            set(saved) != {"screen", "refine", "lineage"}
            or len(saved["screen"]) != TRIALS
            or len(saved["lineage"]) != ROUNDS
        ):
            raise ValueError("Wrong screen or trajectory count")
        pool = c.read(initial(study, arm), saved["screen"][:INITIAL], "screen")
        start = metrics(pool)
        history = []
        for step in range(ROUNDS):
            rows = generation(study, arm, past, blocked, pool, step)
            if rows != saved["lineage"][step]:
                raise ValueError("Changed adaptive trials")
            i = INITIAL + step * N
            group = c.read([r[0] for r in rows], saved["screen"][i : i + N], "screen")
            pool.update(group)
            history.append(
                dict(
                    round=step + 1,
                    methods=dict(Counter(row[1] for row in rows)),
                    winner=metrics(group),
                )
            )
        shortlist = select(pool)
        fine = c.read(shortlist, saved["refine"], "refine")
        for group in (pool, fine):
            for w, observations in group.items():
                if seen.setdefault((w, len(observations)), observations) != observations:
                    raise ValueError("Shared drawing has different measurements")
        paired = metrics({w: pool[w] + fine[w] for w in shortlist})
        pick = paired["winner"]
        proposals[arm] = pick
        reports[arm] = dict(
            initial=start,
            rounds=history,
            screen=metrics(pool),
            shortlist=shortlist,
            refined=paired,
            order=list(pool).index(pick) + 1,
            screen_rank=shortlist.index(pick) + 1,
        )
    total = s.N * (TRIALS + 2 * KEEP) * len(f.ARMS)
    return dict(
        arms=reports,
        proposals=proposals,
        unique=sorted(set(proposals.values())),
        drawings=sum(size == 1 for _, size in seen),
        launches=total,
        repeats=total,
    )
