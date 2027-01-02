"""Interpret subsets of four selected rims, all 726 orders and measured starts.

One oriented wheel can belong to several families. Repeated memberships and
edit orders are different views of the same records. They are not replications.
"""

from __future__ import annotations

from itertools import permutations

from . import brake_replay as audit
from . import fine_brakes as fine
from . import five_brakes as game
from . import restore_symmetry as s

joined, geometry = game.joined, game.geometry
d = s.d
NAME = "tooth-subsets"
DIRECTORY = joined.root(NAME)
PLANS = {
    **{k: game.PLANS[k] for k in ("rules", "service", "limits", "recipe")},
    "two": "brake-refined",
    "eight": "eight-results",
    "nominations": "flexible-finals-plan",
    "protocol": "rules-restore-symmetry",
    "plan": "restore-symmetry-plan",
    "result": "restore-symmetry",
}
FIXED = {
    "rules": d.PIN,
    "recipe": game.tooth_recipe.PIN,
    "limits": d.loads.PIN,
    "service": "86b167865f25ca2d06ca787eac56a0ff659bea396195b2cd57f7ce97497a4ed4",
    "protocol": s.PIN,
    "plan": "51b0d429713a4670a265c763706bb845a130725ab62b32200169d75358bf13eb",
}
FIELDS = ("drawings", "members", "edges", "orders")


def sizes():
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        starts=dict(settings=128),
        drawings=dict(recorded=69),
        members=dict(recorded=76),
        edges=dict(recorded=204),
        orders=dict(recorded=726),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply the trusted Tooth Subsets manifest")
    snap = joined.Snapshot(root, sha256=sha256)
    if snap.counts != sizes():
        raise ValueError("Incomplete Tooth Subsets inventory")
    return snap


def require(docs, pins):
    """Bind the two original selections, common test plan and four subset families."""
    if (
        tuple(docs) != tuple(PLANS)
        or set(pins) != set(PLANS)
        or any(pins[k] != v for k, v in FIXED.items())
        or not all(d.fingerprint(v) for v in pins.values())
    ):
        raise ValueError("Different study, selections or source")
    plan, cfg, report = docs["plan"], docs["protocol"], docs["result"]
    for k in ("two", "eight", "nominations"):
        if cfg["sources"]["reports/" + PLANS[k] + ".json"] != pins[k]:
            raise ValueError("Historical receipt differs from registered selection")
    names = s.poses.nominations(docs["two"]["nominations"], docs["eight"]["nominations"])
    audit.expect(
        docs["nominations"], roles=names, two=pins["two"], eight=pins["eight"], protocol=s.poses.PIN
    )
    audit.expect(cfg, roles=names, steps=list(s.STEPS), credit_unit=s.UNIT)
    expected = {k: s.family(w) for k, w in names.items()}
    audit.expect(plan, groups=expected, protocol=s.PIN, counts=cfg["counts"])
    audit.expect(report, protocol=s.PIN, plan=pins["plan"], version=s.VERSION)
    if (
        not d.fingerprint(report["payload"])
        or not d.fingerprint(report["archive"])
        or tuple(docs["service"]["loads_pN_nm"]) != d.loads.LOADS
    ):
        raise ValueError("Changed payload or brake settings")
    return plan


def member_rows(plan, results):
    """The low bit toggles the first site in ascending order."""
    for role in s.ROLES:
        group = plan["groups"][role]
        r = results["groups"][role]
        for i, w in enumerate(group["wheels"]):
            v = results["scores"][w]
            diff = s.change(results["scores"][r["full"]], v)
            yield dict(
                role=role,
                subset=i,
                drawing=w,
                kept=[j for j in group["sites"] if w[j] != "0"],
                passes=v["robust"],
                credit=v["credit"],
                mask=v["mask"],
                gained=diff["gain"],
                lost=diff["loss"],
                delta_credit=diff["credit"],
                finalist=w == r["full"],
                matched=w in r["matched"],
                count_test=w in r["count_only"],
                chosen=w == r["chosen"],
                best=w == r["best"],
            )


def edge_rows(plan, results):
    """Each unique addition appears once per family, with its multiplicity."""
    from math import factorial

    for role in s.ROLES:
        group = plan["groups"][role]
        sites = group["sites"]
        for before, w in enumerate(group["wheels"]):
            for i, j in enumerate(sites):
                if before & (1 << i):
                    continue
                after = before | (1 << i)
                target = group["wheels"][after]
                size = before.bit_count()
                weight = factorial(size) * factorial(len(sites) - size - 1)
                change = s.change(results["scores"][w], results["scores"][target])
                yield dict(
                    role=role,
                    before=before,
                    after=after,
                    site=j,
                    cut=target[j],
                    drawing=w,
                    edited=target,
                    orders=weight,
                    **change,
                )


def order_rows(plan, results):
    """All additions made from the repeating wheel, including the first failed step."""
    for role in s.ROLES:
        group = plan["groups"][role]
        sites = group["sites"]
        scores = results["scores"]
        for index, seq in enumerate(permutations(sites)):
            subset = 0
            path = [0]
            counts = matched = None
            for step, j in enumerate(seq, 1):
                next_id = subset | (1 << sites.index(j))
                a, b = (scores[group["wheels"][i]] for i in (subset, next_id))
                decline = b["credit"] < a["credit"]
                if counts is None and (decline or b["robust"] < a["robust"]):
                    counts = step
                if matched is None and (decline or int(a["mask"], 16) & ~int(b["mask"], 16)):
                    matched = step
                subset = next_id
                path.append(subset)
            yield dict(
                role=role,
                index=index,
                sites=list(seq),
                subsets=path,
                counts=counts is None,
                matched=matched is None,
                first_count_or_score=counts,
                first_loss_or_score=matched,
            )


def drawing_rows(plan, raw, lab):
    """Each physical orientation and both measurements appear in exactly one row."""
    if sorted(raw) != plan["words"]:
        raise ValueError("Different drawing list")
    for w in plan["words"]:
        follower = lab.follower(w)
        results = {k: game.scores.Result.unpack(raw[w][k]) for k in s.STEPS}
        if len(raw[w]) != len(results):
            raise ValueError("Different field grid")
        yield drawing_row(w, plan["sources"][w], w in plan["controls"], follower, results)


def drawing_row(w, sources, control, follower, results):
    if sources not in ([], ["survey"], ["rims"], ["survey", "rims"]) or type(control) is not bool:
        raise ValueError("Unknown earlier study or invalid control flag")
    out = {}
    for name, step in zip(("short", "fine"), s.STEPS, strict=True):
        item = game.screen(w, results[step])
        del item["drawing"]
        out[name] = item
    return dict(
        drawing=w,
        follower=follower.signature(),
        atoms=len(follower.numbers),
        mass_mDa=follower.mass_mDa,
        control=control,
        previous=sources,
        **out,
    )


def recover(row):
    """Decode and validate both sparse records without the older studies."""
    w = s.poses.wheel(row["drawing"])
    values = {}
    for step, key in zip(s.STEPS, ("short", "fine"), strict=True):
        if "drawing" in row[key]:
            raise ValueError("Repeated wheel identity")
        values[step] = game.recover(dict(drawing=w, **row[key]))
    return values


def load(db, role="league", *, keep=None):
    """Read members/recorded alone. Keep a subset of sites, or all of them by default."""
    if type(role) is not str or role not in s.ROLES:
        raise ValueError("Unknown finalist")
    options = [q for q in joined.rows(db, "members", "recorded") if q["role"] == role]
    (full,) = [q for q in options if q["finalist"] is True]
    group = s.family(full["drawing"])
    sites = group["sites"]
    chosen = sites if keep is None else list(keep)
    if any(type(i) is not int or i not in sites for i in chosen) or len(chosen) != len(set(chosen)):
        raise ValueError("Specify distinct changed sites for this finalist")
    key = sum(1 << sites.index(i) for i in chosen)
    if len(options) != len(group["wheels"]):
        raise ValueError("Missing family members")
    target = options[key]
    if (
        target["drawing"] != group["wheels"][key]
        or target["kept"] != sorted(chosen)
        or target["subset"] != key
        or target["passes"] != int(target["mask"], 16).bit_count()
    ):
        raise ValueError("Altered subset record")
    return target


def start(db, word, i):
    """Look up one start using only drawings/recorded, including work and five brake bits."""
    s.poses.wheel(word)
    if type(i) is not int or i not in range(s.N):
        raise ValueError("Expected start 0 to 127")
    (row,) = [q for q in joined.rows(db, "drawings", "recorded") if q["drawing"] == word]
    steps = {k: fine.observation(v, i) for k, v in recover(row).items()}
    ok = all(q["all_five"] for q in steps.values())
    opening, drive, motion = d.loads.CODE[i]
    return dict(
        drawing=word,
        start=i,
        opening=opening,
        drive=drive,
        condition=motion,
        loads_pN_nm=list(d.loads.LOADS),
        steps=steps,
        robust=ok,
        numerator=sum(q["credit"] for q in steps.values()) if ok else 0,
        divisor=s.UNIT // s.N,
    )


def follow(db, role, sequence):
    """Find an edit path using only orders/recorded and edges/recorded."""
    if type(role) is not str or role not in s.ROLES:
        raise ValueError("Unknown finalist")
    order = list(sequence)
    if any(type(i) is not int for i in order) or len(order) != len(set(order)):
        raise ValueError("Specify a permutation of this finalist's sites")
    paths = joined.rows(db, "orders", "recorded")
    (path,) = [p for p in paths if p["role"] == role and p["sites"] == order]
    edges = [r for r in joined.rows(db, "edges", "recorded") if r["role"] == role]
    steps = {(r["before"], r["site"]): r for r in edges}
    ids = path["subsets"]
    if (
        len(edges) != len(steps)
        or len(ids) != len(order) + 1
        or ids[0]
        or ids[-1] != (1 << len(order)) - 1
    ):
        raise ValueError("Incomplete path")
    chain = [steps[k, j] for k, j in zip(ids[:-1], order, strict=True)]
    if any(e["after"] != t for e, t in zip(chain, ids[1:], strict=True)):
        raise ValueError("Disconnected additions")
    return path, chain


def summary(docs):
    result = docs["result"]["results"]
    major = result["groups"]["league"]
    return dict(
        orientations=len(result["scores"]),
        launches=result["totals"]["launches"],
        measured_per_order=result["measured"],
        orders=sum(x["paths"]["orders"] for x in result["groups"].values()),
        decision=result["decision"],
        simplest=major["chosen"],
        best=major["best"],
        matched=len(major["matched"]),
        count_test=len(major["count_only"]),
        paths=major["paths"],
        payload=docs["result"]["payload"],
        passed=result["totals"]["robust"],
        credit=result["totals"]["credit"],
    )


def _same(left, right):
    if d.encode(left) != d.encode(right):
        raise ValueError("Table does not match the measured gear or its grade")


def _equal(rows, expected):
    for actual, target in zip(rows, expected, strict=True):
        _same(actual, target)


def replay(db):
    """Reconstruct all 69 geometries and rescore every prior and fresh wheel."""
    docs, pins = joined.documents(db, PLANS)
    plan = require(docs, pins)
    _equal(joined.rows(db, "starts", "settings"), game.starts())
    lab = geometry(db)
    lab.verify()
    raw = {}
    for w, row in zip(plan["words"], joined.rows(db, "drawings", "recorded"), strict=True):
        values = recover(row)
        _same(
            row, drawing_row(w, plan["sources"][w], w in plan["controls"], lab.follower(w), values)
        )
        raw[w] = {k: v.pack() for k, v in values.items()}
    if d.stamp(raw) != docs["result"]["payload"]:
        raise ValueError("Changed starting masks or energies")

    def history(origin):
        return {w: raw[w] for w, refs in plan["sources"].items() if origin in refs}

    check, known = s.inventory(docs["protocol"], plan["groups"], history("survey"), history("rims"))
    _same(check, plan)
    _same(s.merge(plan, known, {w: raw[w] for w in plan["queue"]}), raw)
    scores = s.grade(plan, raw)
    _same(scores, docs["result"]["results"])
    for key, builder in zip(FIELDS[1:], (member_rows, edge_rows, order_rows), strict=True):
        _equal(joined.rows(db, key, "recorded"), builder(plan, scores))
    return summary(docs)
