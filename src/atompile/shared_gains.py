"""Find gear edits that preserve working starts across numerical settings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import repair_budget as repair
from .fetch import digest

CONFIG = Path("configs/shared-gains.json")
PIN = "842c8a1f039b62abf9d981ff677b94e2d67e3bc96fe7cad5ebe39eca4db77a14"
PLAN = Path("reports/shared-gains-plan.json")
OUT = Path("reports/shared-gains.json")
PRIOR = Path("reports/inspection-direct.json")
N = repair.checks.N
D, T = repair.D, repair.T
FINE = repair.checks.PANELS
FIELDS = ("20fs", *FINE)
p, c = repair.p, repair.c


def settings():
    cfg = c.bound(CONFIG, PIN)
    if (
        cfg["version"] != "shared-gains-1"
        or (cfg["originals"], cfg["edits"], cfg["starts"]) != (N, D, T)
        or tuple(cfg["fields"]) != FIELDS
        or tuple(cfg["direct"]) != FINE
    ):
        raise ValueError("Wrong comparison")
    for k, v in cfg["sources"].items():
        f = Path(k)
        if f.is_symlink() or digest(f) != v:
            raise ValueError("Changed source " + k)
    return cfg


def mask(values):
    v = np.asarray(values)
    if v.shape != (T,) or v.dtype != bool:
        raise ValueError("Expected one Boolean per launch")
    return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


def starts(bits):
    if type(bits) is not int or bits < 0 or bits >= 1 << T:
        raise ValueError("Launch outside the panel")
    return [i for i in range(T) if bits >> i & 1]


def change(original, edited):
    """Compare inside each setting. Intersect gains only after computing each loss."""
    if not original or list(original) != list(edited):
        raise ValueError("Different settings or order")
    by = {}
    for k, a in original.items():
        b = edited[k]
        before, after = starts(a), starts(b)
        added, lost = starts(b & ~a), starts(a & ~b)
        by[k] = dict(
            before=len(before),
            after=len(after),
            gains=added,
            losses=lost,
            strict=not lost and bool(added),
        )
    common = sorted(set.intersection(*(set(x["gains"]) for x in by.values())))
    strict = all(x["strict"] for x in by.values())
    return dict(settings=by, strict=strict, shared=common, confirmed=strict and bool(common))


def fields():
    panel, seen, answers, _ = repair.inputs()
    names = [list(p.game.edits(name)) for name in panel["drafts"][:N]]
    flat = [w for row in names for w in row]
    note = c.bound(repair.FINE, settings()["sources"][str(repair.FINE)])
    if (
        note["names"] != flat
        or len(set(flat)) != N * (D + 1)
        or note["protocol"] != p.PIN
        or note["submissions"] != repair.rules.settings()["players"]
    ):
        raise ValueError("Changed fine launch order")
    rows = p.h.neighbor_results.archive(
        repair.FINE.with_name(repair.FINE.name + ".gz"), note["archive"], 6_000_000
    )
    if note["payload"] != p.game.stamp(rows):
        raise ValueError("Changed finer masks")
    fine = repair.finer.read(rows, flat)
    mapping = {}
    for i, drawings in enumerate(names):
        for j, name in enumerate(drawings):
            coarse = mask(seen[i] > 0 if j == 0 else answers[i, j - 1])
            mapping[name] = dict(
                zip(FIELDS, (coarse, *[int(r.passed) for r in fine[name]]), strict=True)
            )
    return names, mapping


def screening(names, mapping, reverse=False):
    """Count available improvements, including the ones no team picked."""
    if not names or any(len(a) != D + 1 for a in names):
        raise ValueError("Use an original and all 48 edits")
    flat = [w for row in names for w in row]
    if (
        len(set(flat)) != len(flat)
        or set(flat) != set(mapping)
        or any(tuple(v) != FIELDS for v in mapping.values())
    ):
        raise ValueError("Misaligned grid measurements")
    picks = []
    groups = {s: [] for s in (*FIELDS, "both_fine", "same_fine", "all_fields", "same_fields")}
    order = -1 if reverse else 1
    for i in range(len(names))[::order]:
        row = names[i]
        source = mapping[row[0]]
        for j in range(D)[::order]:
            word = row[j + 1]
            result = change(source, mapping[word])
            outcomes = result["settings"]
            for t in FIELDS:
                if outcomes[t]["strict"]:
                    groups[t].append((i, j))
            if all(outcomes[t]["strict"] for t in FINE):
                groups["both_fine"].append((i, j))
                if set.intersection(*(set(outcomes[t]["gains"]) for t in FINE)):
                    groups["same_fine"].append((i, j))
            if result["strict"]:
                groups["all_fields"].append((i, j))
                if result["confirmed"]:
                    groups["same_fields"].append((i, j))
                picks.append(dict(draft=i, move=j, original=row[0], edited=word, field=result))
    return dict(
        counts={
            tag: dict(
                drafts=len({i for i, _ in pairs}),
                edits=len(pairs),
                cases=[list(a) for a in sorted(pairs)],
            )
            for tag, pairs in groups.items()
        },
        choices=sorted(picks, key=lambda r: (r["draft"], r["move"])),
    )


def roster(reverse=False):
    cfg = settings()
    names, mapping = fields()
    result = screening(names, mapping, reverse)
    if result["counts"]["all_fields"]["cases"] != cfg["eligible"]:
        raise ValueError("The full set of strict edits changed")
    chosen = result["choices"]
    drawings = sorted({x[k] for x in chosen for k in ("original", "edited")})
    if len(drawings) != 11:
        raise ValueError("Different number of drawings")
    # Only the selected masks are needed to regrade direct measurements.
    saved = {w: {s: format(m, "032x") for s, m in mapping[w].items()} for w in drawings}
    return dict(
        version="shared-gains-plan-1",
        protocol=PIN,
        code=digest(Path(__file__)),
        source=repair.rules.PIN,
        fields=saved,
        drawings=drawings,
        starts=T * len(drawings),
        measurements=T * len(drawings) * len(FINE),
        **result,
    )


def load(pin):
    plan = c.bound(PLAN, pin)
    if plan["protocol"] != PIN or plan["code"] != digest(Path(__file__)):
        raise ValueError("Wrong plan")
    return plan


def keys(plan):
    return [(w, i) for w in plan["drawings"] for i in range(T)]


def comparison(plan, records):
    """Direct launches must cover every condition, even if a failure is already known."""
    ordered = keys(plan)
    if (
        set(records) != set(FINE)
        or any(set(v) != set(ordered) for v in records.values())
        or len(ordered) != len(set(ordered))
        or len(ordered) != plan["starts"]
        or len(ordered) * len(FINE) != plan["measurements"]
    ):
        raise ValueError("Unexpected direct settings")
    measured = {}
    for w in plan["drawings"]:
        measured[w] = {step: mask([records[step][w, i] for i in range(T)]) for step in FINE}
    data = []
    for candidate in plan["choices"]:
        src, dst = (candidate[t] for t in ("original", "edited"))
        base = [{s: int(plan["fields"][w][s], 16) for s in FIELDS} for w in (src, dst)]
        if (
            c.write(change(*base)) != c.write(candidate["field"])
            or not candidate["field"]["strict"]
        ):
            raise ValueError("Changed field selection")
        direct = change(measured[src], measured[dst])
        mixed = [
            {**a, **{"direct-" + s: v for s, v in measured[w].items()}}
            for a, w in zip(base, (src, dst), strict=True)
        ]
        shared = change(*mixed)
        if shared["strict"] != direct["strict"]:
            raise ValueError("The selected edit must improve each field")
        data.append(
            dict(
                draft=candidate["draft"],
                move=candidate["move"],
                direct=direct,
                shared=shared["shared"],
                confirmed=shared["confirmed"],
            )
        )
    winners = [(r["draft"], r["move"]) for r in data if r["confirmed"]]
    return dict(
        cases=data,
        strict=sum(r["direct"]["strict"] for r in data),
        same_direct=sum(r["direct"]["confirmed"] for r in data),
        confirmed=len(winners),
        drafts=len({d for d, _ in winners}),
        passing=[list(t) for t in winners],
    )
