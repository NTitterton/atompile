"""Replay the entire submission chain and save the fixed trajectories and scores."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import repair_rounds as score
from atompile.fetch import digest

from . import repair_series as t

x, g = t.x, t.g


def cases(state, *, direct=False):
    if len(state.reports) != len(x.ROUNDS):
        raise ValueError("Complete all rounds first")
    keys = x.REPLAY if direct else x.POLICIES
    indices = range(1 if direct else x.N)
    drafts = [state.paths["neighbors"][i].draft for i in indices]
    paths = {k: [[table[k][i] for table in state.reports] for i in indices] for k in keys}
    unique = set(drafts) | {
        item["target"]
        for rows in paths.values()
        for route in rows
        for item in route
        if item["target"] is not None
    }
    if not direct and unique != set(state.seen):
        raise ValueError("Different trial set")
    masks = {w: state.seen[w].passed for w in sorted(unique)}
    return drafts, paths, masks


def start(plan, last):
    if not plan or not last:
        raise ValueError("Pass the panel and final measurement digest")
    state = t.resume(plan, x.ROUNDS[-1], last)
    drafts, paths, screen = cases(state)
    report, _ = score.panel(drafts, paths, screen, screen)
    binding = dict(
        version="three-repairs-1",
        study=x.PIN,
        plan=plan,
        fit=t.FIT_PIN,
        observations=[t.pin(x.nominal(i)) for i in x.STAGES],
        choices=[t.pin(x.nominal(i, True)) for i in x.ROUNDS],
        scoring=digest(Path(score.__file__)),
        recording=digest(Path(__file__)),
        simulation=digest(Path(t.__file__)),
        decoding=digest(Path(t.order.__file__)),
    )
    data = dict(drafts=drafts, paths=paths)
    return dict(**binding, **report, payload=g.stamp(data)), data, state


def archive(plan, last, *, verify=True, reserve=10):
    if any(p.is_symlink() or p.exists() != verify for p in (score.OUT, score.TAPE)):
        raise ValueError("Only create one result per study")
    doc, data, state = start(plan, last)
    body = t.encode(data)
    if len(body) > score.LIMIT:
        raise ValueError("Oversized trajectories")
    if not verify:
        t.search.m.f.budget(score.OUT.parent, reserve, 2 * score.LIMIT)
        t.search.src.write_once(score.TAPE, gzip.compress(body, mtime=0), False)
    if t.encode(t.search.raw(score.TAPE, score.LIMIT)) != body:
        raise ValueError("Different submitted paths")
    result = dict(**doc, archive=t.pin(score.TAPE))
    t.search.src.write_once(score.OUT, t.encode(result), verify)
    print(score.OUT, t.pin(score.OUT), result["unique"], result["final"], flush=True)
    return result, state


def recorded(pin):
    if not pin:
        raise ValueError("Publish the scores before rechecking them")
    t.pin(score.OUT, pin)
    ref = t.search.load(score.OUT)
    return archive(ref["plan"], ref["observations"][-1])
