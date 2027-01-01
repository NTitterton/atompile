"""Which repairs protect the same gains across field estimates and direct forces?"""

from __future__ import annotations

import json
from pathlib import Path

from . import launch_contact as contact
from . import repair_sensitivity as prior
from .fetch import digest

CONFIG = Path("configs/common-gains.json")
PIN = "8123a25290116dcbe89d477ba96586351a9297a30a7d685f6c878f8434aa2004"
CORNERS = prior.LEVELS
EXTRA = prior.EXTRA
SCHEDULES = (*CORNERS, EXTRA)
STEPS = contact.old.PANELS
MASK = prior.s.ALL


def settings():
    if CONFIG.is_symlink() or digest(CONFIG) != PIN:
        raise ValueError("Different direct test plan")
    cfg = json.loads(CONFIG.read_bytes())
    if any(
        Path(name).is_symlink() or digest(Path(name)) != sha for name, sha in cfg["inputs"].items()
    ):
        raise ValueError("Changed input to the direct check")
    return cfg


def ids(flags):
    if type(flags) is not int or not 0 <= flags <= MASK:
        raise ValueError("Invalid start bits")
    return [j for j in range(128) if flags & (1 << j)]


def changes(first, second):
    """The launch masks use zero-based little-endian bit positions."""
    if set(first) != set(second) or not first:
        raise ValueError("Use matching settings")
    common = MASK
    preserved = True
    wins = 0
    by_step = {}
    for key, v in first.items():
        w = second[key]
        win = prior.wins(v, w)
        gained = w & ~v
        lost = v & ~w
        common &= gained
        preserved = preserved and not lost
        wins += int(win)
        by_step[key] = dict(
            start=v.bit_count(), end=w.bit_count(), gained=ids(gained), lost=ids(lost), win=win
        )
    return dict(
        by_step=by_step,
        wins=wins,
        gains=ids(common),
        preserved=preserved,
        strict=bool(common and preserved),
    )


def select(cfg, drafts, plan, rows, score):
    """Rebuild all corners and keep every edit that won at each of the eight."""
    if (
        len(drafts) != 2048
        or len(set(drafts)) != len(drafts)
        or len(rows) != 448
        or len(plan["cases"]) != cfg["candidates"]
        or score["grades"] != prior.results(prior.settings(), plan["cases"], plan["controls"], rows)
        or score["inertia"] != prior.check_inertia(plan["inertia"], rows)
    ):
        raise ValueError("Could not recover the complete sensitivity comparison")
    values = {w: {**states, EXTRA: plan["controls"][w][EXTRA]} for w, states in rows}
    index = {w: i for i, w in enumerate(drafts)}
    masks = {
        w: {k: prior.s.Outcome.unpack(records[k]).passed for k in SCHEDULES}
        for w, records in values.items()
    }
    chosen = []
    for a, b, players in plan["cases"]:
        if (
            a not in index
            or len(a) != len(b)
            or sum(x != y for x, y in zip(a, b, strict=True)) != 1
        ):
            raise ValueError("Expected one changed tooth on a known draft")
        details = changes(masks[a], masks[b])
        if all(details["by_step"][v]["win"] for v in CORNERS):
            chosen.append(
                dict(index=index[a], original=a, edited=b, players=players, forecast=details)
            )
    chosen.sort(key=lambda p: p["index"])
    main = {row["index"]: row["forecast"]["gains"] for row in chosen if row["forecast"]["strict"]}
    names = sorted({row[k] for row in chosen for k in ("original", "edited")})
    if (
        len(chosen) != cfg["always"]
        or [t["index"] for t in chosen] != cfg["draft_indices"]
        or sum(row["forecast"]["wins"] == len(SCHEDULES) for row in chosen) != cfg["always_nine"]
        or main != {n: cfg["required_starts"] for n in cfg["primary_drafts"]}
        or len(names) != cfg["drawings"]
    ):
        raise ValueError("Different selection or shared gain")
    fields = {w: [values[w][k] for k in cfg["full_grid"]] for w in names}
    return dict(cases=chosen, names=names, fields=fields)


def verdict(before, after, forecast):
    if set(before) != set(STEPS):
        raise ValueError("Require both direct step sizes")
    actual = changes(before, after)
    common = set(forecast["gains"])
    repeated = sorted(set(actual["gains"]) & common)
    additional = sorted(set(actual["gains"]) - common)
    return dict(
        direct=actual,
        confirmed_gains=repeated,
        other_gains=additional,
        confirmed=bool(forecast["strict"] and actual["preserved"] and repeated),
    )


def evaluate(plan, tables):
    if sorted(tables) != plan["names"] or sorted(plan["fields"]) != plan["names"]:
        raise ValueError("Expected the selected original and edited drawings")
    masks = contact.panel_masks(tables)
    records = {w: {step: masks[step][w] for step in STEPS} for w in tables}
    field = {w: [prior.s.Outcome.unpack(x) for x in row] for w, row in plan["fields"].items()}
    errors = contact.estimates(records, field)
    decisions = []
    for case in plan["cases"]:
        u, v = case["original"], case["edited"]
        grade = verdict(records[u], records[v], case["forecast"])
        torque = contact.old.compare(tables[u], tables[v])
        details = []
        for step in STEPS:
            stats = grade["direct"]["by_step"][step]
            for j in sorted(set(stats["gained"] + stats["lost"] + case["forecast"]["gains"])):
                loc = contact.motion.pilot.start(j)
                details.append(
                    dict(
                        step=step,
                        start=j,
                        original=tables[u][step][loc],
                        edited=tables[v][step][loc],
                    )
                )
        decisions.append(
            dict(
                index=case["index"],
                original=u,
                edited=v,
                primary=case["forecast"]["strict"],
                **grade,
                matched=torque,
                checks=details,
            )
        )
    primary = [d for d in decisions if d["primary"]]
    if len(primary) != 2 or len(decisions) != 8:
        raise ValueError("Incomplete direct panel")
    return dict(
        success=all(r["confirmed"] for r in primary),
        recovered=sum(r["confirmed"] for r in primary),
        any_common_win=sum(r["direct"]["strict"] for r in decisions),
        cases=decisions,
        field_errors=errors,
    )
