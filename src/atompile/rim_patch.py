"""Compare the same 29 atoms in 88 repairs with the two relaxed shapes of their parent."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import gear_recovery as api

RULES = "ee6e87f7d0c4995da24572bd85348ca42a27932d39493fe633623ed8ab052d2f"
ZERO, ON, OFF = "zero", "04-", "04-.off"
task, st = api.task, api.st


def addresses(gear):
    """Identity in the drawing, before a single relaxation."""
    z, x = st.atoms.numbers_and_positions(gear)
    keys = [(int(t), *row) for t, row in zip(z, x, strict=True)]
    if len(set(keys)) != len(keys):
        raise ValueError("Cannot follow identical sites")
    return keys


def lengths(x):
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite site positions")
    i, j = np.triu_indices(len(x), 1)
    return np.linalg.norm(x[i] - x[j], axis=1)


def compare(a, b, current):
    """Report the local coordinate on the reference chord and errors from both ends."""
    if a.ndim != 1 or any(v.shape != a.shape or not np.isfinite(v).all() for v in (a, b, current)):
        raise ValueError("Different distance inventories")
    d = b - a
    norm = float(np.sum(d * d))
    if norm <= 0:
        raise ValueError("No change between references")
    x = current - a
    y = current - b
    return dict(
        A=float(np.sqrt(np.sum(x * x) / norm)),
        B=float(np.sqrt(np.sum(y * y) / norm)),
        progress=float(np.sum(x * d) / norm),
    )


def label(distances, radius):
    if not 0 < radius < 0.5:
        raise ValueError("Keep the two regions separate")
    if distances is None:
        return "missing"
    a, b = (distances[k] for k in ("A", "B"))
    if not np.isfinite([a, b]).all() or min(a, b) < 0 or a + b < 1 - 1e-9 or abs(a - b) > 1 + 1e-9:
        raise ValueError("Impossible shape errors")
    return "A" if a <= radius else "B" if b <= radius else "other"


def fraction(start, end, mask):
    """Share of squared motion from the actual hub frame, including hydrogen."""
    if start.ndim != 2 or end.shape != start.shape or start.shape[1] != 3:
        raise ValueError("Different atom orders")
    if len(mask) != len(set(mask)) or any(not 0 <= j < len(start) for j in mask):
        raise ValueError("Repeated or missing patch atom")
    w = np.sum((end - start) ** 2, axis=1)
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite displacements")
    total = float(w.sum())
    return float(w[mask].sum() / total) if total else None


@dataclass(frozen=True)
class Patch:
    plan: dict
    shape_a: np.ndarray
    shape_b: np.ndarray
    lookup: dict

    def state(self, gear, point):
        if point is None:
            return None
        if (
            point.gear["gear"] != gear
            or point.gear["drawing"] != self.plan["links"][gear]["drawing"]
        ):
            raise ValueError("Different site order")
        part = self.lookup[gear]
        y = point.data[:, :3]
        i, j = part["gap"]
        return dict(
            **compare(self.shape_a, self.shape_b, lengths(y[part["core"]])),
            gap_A=float(np.linalg.norm(y[i] - y[j])),
            state=point.record["state_sha256"],
        )

    def trial(self, move, gear, points, case):
        seq = {v.name: v for v in points}
        if len(seq) != len(points) or tuple(seq) not in ((), (ZERO,), (ZERO, ON), (ZERO, ON, OFF)):
            raise ValueError("Broken load history")
        states = {k: self.state(gear, seq.get(k)) for k in (ZERO, ON, OFF)}
        release = case["back"]
        resolved = case["valid"] and release is not None and release["status"] == "resolved"
        if (OFF in seq) != (release is not None and release["status"] != "stopped"):
            raise ValueError("Release and grade disagree")
        share = None
        if OFF in seq:
            before, after = seq[ZERO], seq[OFF]
            diff = after.data[:, :3] - before.data[:, :3]
            maximum = float(np.linalg.norm(diff, axis=1).max())
            energy = after.record["energy_eV"] - before.record["energy_eV"]
            if (
                abs(maximum - release["max_A"]) > 1e-12
                or abs(energy - release["change_eV"]) > 1e-10
            ):
                raise ValueError("Wrong release measurement")
            share = fraction(before.data[:, :3], after.data[:, :3], self.lookup[gear]["mask"])
        return dict(
            move=move,
            gear=gear,
            states=states,
            valid=resolved,
            returns=case["returns"] if resolved else None,
            passed=case["passed"],
            twist_mdeg=case["along_mdeg"],
            release=None if release is None else release["status"],
            maximum_A=None if release is None else release.get("max_A"),
            change_eV=None if release is None else release.get("change_eV"),
            patch_share=share,
        )


def reference(cfg, stock, drawing, points):
    """Follow atoms from unrelaxed coordinates only, then measure the parent excursion."""
    name = task.PARENT
    rule = cfg["sites"]
    if cfg["parent"] != name or cfg["key"] != ON or cfg["cases"] != task.TOTAL:
        raise ValueError("Unknown comparison")
    before, after = points[ZERO], points[OFF]
    parent = stock[name]
    if before.gear != parent or after.gear != parent or points[ON].record["nominal_pN_nm"] != -1265:
        raise ValueError("Different reference geometry or load")
    x, y = before.data[:, :3], after.data[:, :3]
    distances = np.linalg.norm(y - x, axis=1)
    core = np.flatnonzero(distances > rule["core_A"]).tolist()
    mask = np.flatnonzero(distances > rule["mask_A"]).tolist()
    if (
        core != rule["core"]
        or len(mask) != rule["mask_count"]
        or np.argsort(-distances)[:2].tolist() != rule["gap"]
    ):
        raise ValueError("Unexpected original hot sites")
    keys = addresses(parent)
    common = set(keys)
    links, lookup = {}, {}
    names = [name] + [api.score.name(drawing, k) for k in range(task.TOTAL)]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate repair")
    for key in names:
        gear = stock[key]
        sites = addresses(gear)
        if (
            key != gear["gear"]
            or len(sites) != len(keys)
            or gear["pair_mDa"] != task.MASS
            or api.old.signals.identity(gear) != gear["drawing"]
        ):
            raise ValueError("Different drawing or size")
        common.intersection_update(sites)
        index = {v: i for i, v in enumerate(sites)}
        if any(keys[i] not in index for i in mask):
            raise ValueError("Changed site inside patch")
        groups = {"mask": mask, "core": core, "gap": rule["gap"]}
        assigned = {k: [index[keys[i]] for i in group] for k, group in groups.items()}
        links[key] = dict(
            drawing=gear["drawing"], mapping=task.game.fingerprint(assigned), core=assigned["core"]
        )
        lookup[key] = assigned
    if len(common) != rule["common"]:
        raise ValueError("Different common drawing")
    a, b = lengths(x[core]), lengths(y[core])
    scale = float(np.sqrt(np.mean((b - a) ** 2)))
    if len(a) != 406 or abs(scale - 0.071159368275443) > 1e-12:
        raise ValueError("Unrecognized pair displacement")
    plan = dict(
        rules=RULES,
        zero=before.record["state_sha256"],
        release=after.record["state_sha256"],
        common=len(common),
        mask=mask,
        core=core,
        pairs=len(a),
        scale_A=scale,
        gap_A=[float(np.linalg.norm(z[rule["gap"][0]] - z[rule["gap"][1]])) for z in (x, y)],
        links=links,
    )
    return Patch(plan, a, b, lookup)


def summarize(rows, radius):
    """Grade returns without letting invalid cycles help either constant predictor."""
    totals = Counter()
    transitions = Counter()
    solved = Counter()
    for row in rows:
        a, b = (label(row["states"][k], radius) for k in (ZERO, OFF))
        transitions[a + "->" + b] += 1
        if a not in ("A", "B"):
            totals["abstain"] += 1
        if not row["valid"]:
            totals["unresolved"] += 1
            continue
        if "missing" in (a, b) or type(row["returns"]) is not bool:
            raise ValueError("Missing resolved measurements")
        returned = row["returns"]
        totals["always" if returned else "never"] += 1
        if returned:
            solved[a + "->" + b] += 1
        if a in ("A", "B"):
            totals["correct" if (a == "B") == returned else "wrong"] += 1
    counts = {
        k: totals[k] for k in ("correct", "wrong", "abstain", "unresolved", "always", "never")
    }
    return dict(
        radius=radius, n=len(rows), **counts, shapes=dict(transitions), returned=dict(solved)
    )


def report(cfg, patch, docs, trials):
    moves = list(api.proposals(docs))
    cases = docs["screen"]["readings"]
    names = {m["gear"] for m in moves}
    if len(cases) != task.TOTAL or len(names) != task.TOTAL:
        raise ValueError("Different screen")
    lookup = {m["gear"]: (m["move"], case) for m, case in zip(moves, cases, strict=True)}
    rows = []
    for key, points in trials:
        if key not in lookup:
            raise ValueError("Duplicate or unexpected trial")
        move, case = lookup.pop(key)
        rows.append(patch.trial(move, key, list(points), case))
    if lookup:
        raise ValueError("Missing trial")
    rows.sort(key=lambda x: x["move"])
    return dict(
        plan=patch.plan,
        rows=rows,
        primary=summarize(rows, cfg["primary"]),
        sensitivity=[summarize(rows, k) for k in cfg["sensitivity"]],
    )


def replay(cfg, db):
    docs, pins = api.plans(db)
    api.screen(docs, pins, api.records(db, "screen"))
    stock = st.inventory(db)
    (original,) = (
        v for v in api.trials(db, "untreated") if v["gear"] == task.PARENT and v["level"] == "high"
    )
    ref = {p.name: p for p in api.points(db, original, stock=stock)}
    patch = reference(cfg, stock, docs["drawing"], ref)
    trials = ((t["gear"], api.points(db, t, stock=stock)) for t in api.trials(db, "screen"))
    return report(cfg, patch, docs, trials)
