"""Search the published inspection masks with a budget of one launch sweep."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import inspection_checks as checks
from . import launch_refinement as finer
from . import repair_orders as rules
from .fetch import digest

p, c = rules.p, rules.c
D, T = rules.D, rules.T
OUT = Path("reports/repair-budget.json")
RAW = OUT.with_name(OUT.name + ".gz")
STEPS = Path("reports/repair-budget-steps.json")
FINE = Path("reports/inspection-steps.json")
EMPTY = 65535
LIMIT = 16_000_000
TIMING = ("historical", "failures", "passes")


def placement(ok, split, mode):
    if mode not in TIMING:
        raise ValueError("Unknown order")
    if mode == "failures":
        return np.zeros_like(split)
    if mode == "passes":
        return np.broadcast_to(ok.sum(1)[:, None], split.shape)
    return split


@dataclass
class Trial:
    """A certificate is earned on the last required observation."""

    cost: np.ndarray
    strict: np.ndarray
    witness: np.ndarray


def visit(ok, answers, rank, split):
    """Cost of a single attempt for each proposal, independent of the designer.

    Entries in rank list old successes, then old failures, each in probe
    order. Insert the recovery block after split working starts. Stop it at
    the first gain. Abandon the attempt as soon as improvement is impossible.
    """
    n = len(ok)
    passed = ok.sum(1)[:, None]
    if (
        ok.dtype != bool
        or answers.dtype != bool
        or ok.shape != (n, T)
        or answers.shape != (n, D, T)
        or rank.shape != answers.shape
        or rank.dtype != np.uint8
        or split.shape != (n, D)
        or split.dtype.kind not in "ui"
        or (split < 0).any()
        or (split > passed).any()
        or np.any(np.sort(rank, axis=2) != np.arange(T, dtype=np.uint8))
    ):
        raise ValueError("Invalid probe order or measurements")
    was = np.arange(T) < passed[..., None]
    if not np.all(np.take_along_axis(ok[:, None, :], rank, axis=2) == was):
        raise ValueError("Probe blocks mix old passes and failures")
    now = np.take_along_axis(answers, rank, axis=2)
    bad = was & ~now
    good = ~was & now
    loss = bad.any(2)
    gain = good.any(2)
    first_bad = np.where(loss, bad.argmax(2) + 1, passed)
    first_good = good.argmax(2)
    witness = np.take_along_axis(rank, first_good[..., None], axis=2)[..., 0].astype(np.int64)
    probes = np.where(gain, first_good + 1 - passed, T - passed)
    # No failing start at all makes improvement impossible before the first call.
    before = loss & (first_bad <= split)
    cost = np.where(
        passed == T, 0, np.where(before, first_bad, np.where(gain, first_bad, split) + probes)
    )
    strict = gain & ~loss
    if np.any(cost > T) or np.any(cost < 0) or np.any(strict & (cost <= passed)):
        raise ValueError("Invalid stop time")
    return Trial(cost, strict, np.where(strict, witness, -1))


def outcome(order, trial):
    """Total cost and first verified gain, stopping at success or exhausting all edits."""
    n = len(order)
    if (
        order.shape != (n, D)
        or order.dtype != np.uint8
        or np.any(np.sort(order, axis=1) != np.arange(D, dtype=np.uint8))
    ):
        raise ValueError("Each edit must occur exactly once")
    gain = np.take_along_axis(trial.strict, order, axis=1)
    ticks = np.take_along_axis(trial.cost, order, axis=1).cumsum(1)
    possible = gain.any(1)
    number = np.where(possible, gain.argmax(1), D - 1)
    idx = np.arange(n)
    used = ticks[idx, number]
    move = order[idx, number].astype(np.int64)
    witness = trial.witness[idx, move]
    return np.stack([used, np.where(possible, move, -1), witness, number + 1], axis=1).astype(
        np.int64
    )


def trace(order, rank, ok, answers, split, limit=T):
    """Actually request at most limit launch outcomes per draft.

    The simulator is a lookup into the previously measured table. The
    control flow sees one bit at a time. Values after stopping are padding.
    """
    n = len(order)
    if type(limit) is not int or not 1 <= limit <= D * T:
        raise ValueError("Invalid allowance")
    tape = np.full((n, limit), EMPTY, dtype="<u2")
    stop = np.zeros((n, 4), dtype=np.int64)
    stop[:, 1:3] = -1
    for i in range(n):
        k = int(ok[i].sum())
        if k == T:
            continue
        count = 0
        for j, action in enumerate(order[i].tolist(), 1):
            stop[i, 3] = j
            probes = rank[i, action].tolist()
            before = int(split[i, action])
            remaining = k
            witness = -1
            done = False
            for start in probes[:before] + probes[k:] + probes[before:k]:
                working = bool(ok[i, start])
                if witness >= 0 and not working:
                    continue
                bit = bool(answers[i, action, start])
                tape[i, count] = 2 * (T * action + start) + int(bit)
                count += 1
                if working:
                    if not bit:
                        break
                    remaining -= 1
                elif bit:
                    witness = start
                elif start == probes[-1]:
                    break
                if remaining == 0 and witness >= 0:
                    stop[i, 1:3] = (action, witness)
                    done = True
                    break
                if count == limit:
                    break
            if count == limit or done:
                break
        stop[i, 0] = count
    return tape, stop


def audit(tape, ok, answers):
    """Independently validate each response and the reason to stop or move on."""
    if (
        tape.ndim != 2
        or tape.dtype != np.dtype("<u2")
        or not 1 <= tape.shape[1] <= D * T
        or ok.shape != (len(tape), T)
        or ok.dtype != bool
        or answers.shape != (len(tape), D, T)
        or answers.dtype != bool
    ):
        raise ValueError("Invalid transcript")
    result = np.zeros((len(tape), 4), np.int64)
    result[:, 1:3] = -1
    for i, track in enumerate(tape):
        alive = set(np.flatnonzero(ok[i]).tolist())
        dead = set(range(T)) - alive
        used = set()
        current = None
        found = False
        length = 0
        for value in track.tolist():
            if value == EMPTY:
                break
            if found or not dead or value >= 2 * D * T:
                raise ValueError("Paid after stopping or invalid query")
            action, start = divmod(value // 2, T)
            bit = bool(value % 2)
            if current is None:
                if action in used:
                    raise ValueError("Retried a rejected move")
                used.add(action)
                current = action
                visits = set()
                recovered = None
            if start in visits or current != action or bit != bool(answers[i, action, start]):
                raise ValueError("Repeated probe, premature change or invented answer")
            if recovered is not None and start in dead:
                raise ValueError("Repeated search for a witness")
            visits.add(start)
            length += 1
            if start in dead and bit:
                recovered = start
            if (start in alive and not bit) or (recovered is None and dead <= visits):
                current = None
            elif alive <= visits and recovered is not None:
                found = True
                result[i, 1:3] = (action, recovered)
        if np.any(track[length:] != EMPTY) or (
            length < tape.shape[1]
            and dead
            and not found
            and (len(used) != D or current is not None)
        ):
            raise ValueError("Unfinished proof or nonfinal padding")
        result[i, 0] = length
        result[i, 3] = len(used)
    return result


def verify_prefix(full, paid, limit=T):
    success = (full[:, 1] >= 0) & (full[:, 0] <= limit)
    if (
        (paid[:, 0] != np.minimum(full[:, 0], limit)).any()
        or (paid[:, 1:3] != np.where(success[:, None], full[:, 1:3], -1)).any()
        or (success & (full[:, 3] != paid[:, 3])).any()
    ):
        raise ValueError("Short and full searches disagree")


def curve(rows):
    return {str(n): int(((rows[:, 1] >= 0) & (rows[:, 0] <= n)).sum()) for n in rules.BUDGETS}


def compare(a, b):
    """Apply the published paired bootstrap to one binary decision per gear."""
    if a.shape != (p.EVAL,) or b.shape != a.shape or a.dtype != bool or b.dtype != bool:
        raise ValueError("One decision per original drawing")
    delta = a.astype(np.int64) - b.astype(np.int64)
    return dict(
        a=int(a.sum()),
        b=int(b.sum()),
        both=int((a & b).sum()),
        neither=int((~a & ~b).sum()),
        a_only=int((a & ~b).sum()),
        b_only=int((b & ~a).sum()),
        difference=float(delta.mean()),
        bootstrap=checks.grades.interval(delta * D, p.BOOTSTRAP),
    )


def inputs():
    cfg = rules.settings()
    panel, seen = c.before(cfg["sources"][str(p.PLAN)], cfg["sources"][str(p.INIT)])
    answers = c.measured(panel, "alternatives", cfg["outcomes"], cfg["players"]) > 0
    old = c.bound(p.REPORT, cfg["grades"])
    if old["alternatives"] != cfg["outcomes"] or old["picks"] != cfg["players"]:
        raise ValueError("Changed posted grades")
    return panel, seen, answers, old


def assemble(order, answers, old, reverse=False):
    ok = order.seen > 0
    if answers.shape != (p.EVAL, D, T) or answers.dtype != bool:
        raise ValueError("Expected the full published outcome panel")
    strict = ~(ok[:, None, :] & ~answers).any(2) & (~ok[:, None, :] & answers).any(2)
    possible = int(strict.any(1).sum())
    if possible != old["panel"]["with_strict"]["count"]:
        raise ValueError("Changed eligible set")
    teams = {}
    archive = {}
    actual = {}
    testers = rules.PROBE
    for name in testers[::-1] if reverse else testers:
        rank = order.probe[name]
        for mode in TIMING[::-1] if reverse else TIMING:
            prefix = placement(ok, order.first, mode)
            tries = visit(ok, answers, rank, prefix)
            if not np.array_equal(tries.strict, strict):
                raise ValueError("Different strict improvements")
            for label, (designer, tester) in rules.TEAMS.items():
                if tester != name:
                    continue
                proposal = order.design[designer]
                full = outcome(proposal, tries)
                earned = curve(full)
                if earned[str(D * T)] != possible:
                    raise ValueError("Exhaustive coverage changed")
                row = teams.setdefault(label, dict(timing={}))
                row["timing"][mode] = earned
                if mode != TIMING[0]:
                    continue
                tape, paid = trace(proposal, rank, ok, answers, prefix)
                verify_prefix(full, paid)
                if not np.array_equal(audit(tape, ok, answers), paid):
                    raise ValueError("Unable to reproduce queries")
                actual[label] = paid[:, 1] >= 0
                first = strict[np.arange(p.EVAL), proposal[:, 0]]
                if (
                    np.any(first & ~actual[label])
                    or int(first.sum()) != old["observed"]["designers"][designer]["strict"]
                    or np.any((paid[:, 3] == 1) & actual[label] & ~first)
                ):
                    raise ValueError("Changed first proposal or missed a guaranteed gain")
                row.update(
                    single=int(first.sum()),
                    verified=int(actual[label].sum()),
                    additional=int((~first & actual[label]).sum()),
                    calls=int(paid[:, 0].sum()),
                    attempts=int(paid[:, 3].sum()),
                    ever=int((full[:, 1] >= 0).sum()),
                    full_calls=int(full[:, 0].sum()),
                    trials_by_depth={
                        str(k): int(((paid[:, 3] == k) & actual[label]).sum())
                        for k in range(1, D + 1)
                        if np.any((paid[:, 3] == k) & actual[label])
                    },
                )
                archive[label] = dict(
                    # For each draft store the paid transcript and the unbounded
                    # stopping cost, successful move and witness (-1 if none), depth.
                    queries=c.packed(tape),
                    full=c.packed(full.astype("<i2")),
                )
    left, right = rules.PRIMARY
    return dict(
        opportunities=possible,
        drafts=p.EVAL,
        budget=T,
        teams=teams,
        primary=compare(actual[left], actual[right]),
    ), archive


def calculate(pin, reverse):
    saved = c.bound(rules.PLAN, pin)
    order = rules.rankings(reverse)
    if c.write(order.stamp()) != c.write(saved):
        raise ValueError("Rankings changed before grading")
    panel, seen, answers, old = inputs()
    if order.words != panel["drafts"] or not np.array_equal(order.seen, seen):
        raise ValueError("Mismatched originals")
    results, archive = assemble(order, answers, old, reverse)
    return dict(
        version="repair-budget-1",
        protocol=rules.PIN,
        orders=pin,
        code=digest(Path(__file__)),
        **results,
    ), archive


def recount(pin, results):
    """Recover the primary scores using only the evidence for paid calls."""
    doc = c.bound(OUT, results)
    if (
        doc["version"] != "repair-budget-1"
        or doc["protocol"] != rules.PIN
        or doc["orders"] != pin
        or digest(rules.PLAN) != pin
        or doc["code"] != digest(Path(__file__))
        or RAW.is_symlink()
        or RAW.stat().st_size > LIMIT
        or digest(RAW) != doc["archive"]
    ):
        raise ValueError("Changed evidence")
    with gzip.open(RAW, "rb") as handle:
        raw = handle.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized query log")
    archive = json.loads(raw)
    if (
        c.write(archive) != raw
        or set(archive) != set(rules.TEAMS)
        or set(doc["teams"]) != set(rules.TEAMS)
    ):
        raise ValueError("Missing team or noncanonical transcript")
    panel, status, answer, _ = inputs()
    actual = {}
    for name, row in archive.items():
        tape = c.unpacked(row["queries"], "<u2", (p.EVAL, T))
        full = c.unpacked(row["full"], "<i2", (p.EVAL, 4))
        paid = audit(tape, status > 0, answer)
        verify_prefix(full, paid)
        stored = doc["teams"][name]
        success = paid[:, 1] >= 0
        if (
            int(success.sum()) != stored["verified"]
            or int((success & (paid[:, 3] == 1)).sum()) != stored["single"]
            or int((success & (paid[:, 3] > 1)).sum()) != stored["additional"]
            or int(paid[:, 0].sum()) != stored["calls"]
            or int(paid[:, 3].sum()) != stored["attempts"]
            or curve(full) != stored["timing"][TIMING[0]]
        ):
            raise ValueError("Score disagrees with transcript")
        actual[name] = paid
    if compare(*(actual[k][:, 1] >= 0 for k in rules.PRIMARY)) != doc["primary"]:
        raise ValueError("Changed paired comparison")
    return panel, actual


def recheck(queries, matrices):
    """No new choices on a finer grid, including the newly working start."""
    amount = len(queries)
    if (
        set(matrices) != set(checks.PANELS)
        or queries.shape != (amount, 4)
        or queries.dtype.kind != "i"
        or not amount
        or any(v.dtype != bool or v.shape != (amount, D + 1, T) for v in matrices.values())
    ):
        raise ValueError("Mismatched refinements")
    accepted = []
    both = []
    detail = []
    for i, (_, move, witness, _) in enumerate(queries.tolist()):
        if move == -1 and witness == -1:
            continue
        if not (0 <= move < D and 0 <= witness < T):
            raise ValueError("Invalid edit or witness")
        accepted.append(i)
        reports = {}
        for t in checks.PANELS:
            before = matrices[t][i, 0]
            after = matrices[t][i, move + 1]
            gain = np.flatnonzero(~before & after).tolist()
            lost = np.flatnonzero(before & ~after).tolist()
            reports[t] = dict(
                gains=gain,
                losses=lost,
                strict=not lost and bool(gain),
                confirmed=not lost and witness in gain,
            )
        if all(item["confirmed"] for item in reports.values()):
            both.append(i)
        detail.append(dict(draft=i, move=move, witness=witness, by_step=reports))
    stats = {
        t: {k: sum(int(x["by_step"][t][k]) for x in detail) for k in ("confirmed", "strict")}
        for t in checks.PANELS
    }
    return dict(coarse=accepted, confirmed=both, by_step=stats, cases=detail)


def refine(pin, results, steps):
    panel, actions = recount(pin, results)
    names = [w for name in panel["drafts"][: checks.N] for w in p.game.edits(name)]
    doc = c.bound(FINE, steps)
    if (
        doc["protocol"] != p.PIN
        or doc["submissions"] != rules.settings()["players"]
        or doc["names"] != names
        or len(set(names)) != checks.N * (D + 1)
    ):
        raise ValueError("Different verification panel")
    rows = p.h.neighbor_results.archive(
        FINE.with_name(FINE.name + ".gz"), doc["archive"], 6_000_000
    )
    if p.game.stamp(rows) != doc["payload"]:
        raise ValueError("Changed refinement masks")
    states = finer.read(rows, names)
    matrices = {
        tag: np.array([p.screen.flags(states[w][j].passed) for w in names], dtype=bool).reshape(
            checks.N, D + 1, T
        )
        for j, tag in enumerate(checks.PANELS)
    }
    return dict(
        version="repair-budget-steps-1",
        coarse=results,
        fine=steps,
        protocol=rules.PIN,
        n=checks.N,
        code=digest(Path(__file__)),
        teams={k: recheck(q[: checks.N], matrices) for k, q in actions.items()},
    )
