"""Replay Eight Moves on CPU from a Rim Replays snapshot.

Read only problems for blind play. Measured rewards belong to the exact recorded
rim and orientation. Field estimates, direct nominees and reused reference
measurements have separate tables.
"""

from __future__ import annotations

import json
from itertools import islice

import numpy as np

from . import brake_replay as audit
from . import eight_finals as direct
from . import five_brakes as gear

grade = direct.results
f, e, d, p = grade.f, grade.e, grade.d, gear.p
votes = f.votes
joined = gear.joined
geometry = gear.geometry
NAME = "rim-replays"
DIRECTORY = joined.root(NAME)
PLANS = {
    **{
        k: gear.PLANS[k]
        for k in (
            "rules",
            "encoding",
            "service",
            "limits",
            "recipe",
            "original",
            "history",
            "plan",
            "tasks",
            "fit",
        )
    },
    "protocol": "rules-eight-moves",
    "draw": "eight-drawings",
    "answers": "eight-moves",
    "coarse": "eight-coarse",
    "fine": "eight-fields",
    "results": "eight-results",
    "contact": "eight-finals",
}
FIXED = {
    "protocol": e.PIN,
    "rules": d.PIN,
    "encoding": p.PIN,
    "limits": d.loads.PIN,
    "recipe": gear.tooth_recipe.PIN,
    "draw": "09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051",
    "plan": "61abe7ecb644efef9c8f6e20e9394f69a83baaeb1a47bfbc1ad191f671ee479d",
    "tasks": "9bcfc7ed62c7d9a0a2623472c4d3366e166bf4cb1ccb2a4fbf8b1a312a91aaa2",
    "fit": "ac22eb27b355a307169628a169f46e6661bba2da02b1f35b9ba5d9ff72fd2020",
}
RAW = ("original", "history", "answers", "coarse", "fine", "contact")
STAGES = tuple(f.PANELS)
MODELS = e.GROUPS * e.N
ARMS = e.PLAYERS
expect = audit.expect


def counts(coarse, fine, nominees):
    if (
        not all(type(v) is int for v in (coarse, fine, nominees))
        or not 0 <= nominees <= 2
        or not e.N <= fine <= min(coarse, e.N * (len(ARMS) + 1))
        or not coarse <= e.N + e.GAMES
    ):
        raise ValueError("Wrong number of unique rims or finalists")
    contacts = {"reference": 1280}
    if nominees:
        contacts["final"] = 1280 * nominees
    return dict(
        plans={"settings": len(PLANS)},
        rotors={"geometry": 2},
        cuts={"geometry": 1},
        starts={"settings": 128},
        problems={"blind": e.N},
        turns={"paths": e.GAMES},
        prompts={"model": MODELS},
        logits={"model": MODELS * len(votes.DESIGNERS)},
        fields={"coarse": coarse, "fine": fine * 2},
        scores={"terminal": e.N * len(e.JOINT)},
        launches=contacts,
    )


def sizes(docs):
    return counts(*(docs[m]["layout"]["simulated"] for m in STAGES), len(docs["contact"]["names"]))


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Rim Replays manifest")
    db = joined.Snapshot(root, sha256=sha256)
    fields = db.counts.get("fields", {})
    if db.counts != counts(
        fields.get("coarse", 0),
        fields.get("fine", 0) // 2,
        db.counts.get("launches", {}).get("final", 0) // 1280,
    ):
        raise ValueError("Changed table inventory")
    return db


def require(docs, pins):
    if (
        tuple(docs) != tuple(PLANS)
        or set(pins) != set(docs)
        or any(not d.fingerprint(v) for v in pins.values())
        or any(pins[k] != v for k, v in FIXED.items())
    ):
        raise ValueError("Different Eight Moves study")
    expect(docs["protocol"], players=list(ARMS), seeds=list(p.SEEDS), model=p.MODEL)
    expect(docs["tasks"], protocol=p.PIN, design=pins["plan"])
    expect(docs["fit"]["plan"], protocol=p.PIN, inputs=pins["tasks"], design=pins["plan"])
    expect(docs["fit"], adapters=18, rows=80640, steps=5040)
    expect(
        docs["original"], service=pins["service"], rules=pins["limits"], loads=list(d.loads.LOADS)
    )
    expect(docs["history"], service=pins["service"])
    starts = [item["initial"] for item in docs["draw"]["drawings"]]
    expect(
        docs["draw"],
        version="eight-drawings-1",
        protocol=e.PIN,
        drawings=e.material(starts),
        inventory=e.verify(starts, set(), set()),
    )
    a = docs["answers"]
    expect(a["job"], tasks=pins["tasks"], fit=pins["fit"], plan=pins["draw"], protocol=e.PIN)
    expect(
        a,
        version="eight-moves-1",
        groups=e.GROUPS,
        scores=votes.CELLS,
        questions=MODELS,
        decisions=e.GAMES,
        tokens=MODELS * p.USED,
        frames=e.paths(starts, a["actions"]),
    )
    for mode in STAGES:
        expect(docs[mode], version="eight-fields-1")
        expect(
            docs[mode]["job"], choices=pins["answers"], plan=pins["draw"], protocol=e.PIN, mode=mode
        )
        f.verify_layout(mode, a, starts, docs[mode]["layout"])
    r = docs["results"]
    expect(
        r,
        version="eight-results-1",
        choices=pins["answers"],
        protocol=e.PIN,
        coarse_report=pins["coarse"],
        fine_report=pins["fine"],
        decisions=e.GAMES,
        model_questions=MODELS,
        distinct_questions=a["unique_model_prompts"],
    )
    expect(
        docs["contact"],
        version="eight-finals-1",
        protocol=e.PIN,
        choices=pins["answers"],
        control=pins["original"],
        finalists=pins["results"],
        kernels=docs["original"]["kernels"],
        names=direct.roster(r),
        nominations=r["nominations"],
        loads=list(d.loads.LOADS),
    )
    sizes(docs)
    return starts


def problems(db):
    """Read one table with all schedules, independent of replies and simulations."""
    yield from joined.rows(db, "problems", "blind")


def query(problem, answers=(), *, independent=False):
    """Return just the next masked wheel. Apply previous pairs unless asked to hide them."""
    i = problem["index"]
    if (
        type(i) is not int
        or not 0 <= i < e.N
        or type(answers) not in (list, tuple)
        or len(answers) >= e.MOVES
        or type(independent) is not bool
        or problem["sites"] != list(map(list, e.order(i)))
    ):
        raise ValueError("Supply a schedule and up to seven previous pairs")
    w = problem["initial"]
    d.s.number(w)
    for sites, code in zip(e.order(i)[: len(answers)], answers, strict=True):
        w = d.complete(d.pattern(w, sites), code)
    return d.pattern(problem["initial"] if independent else w, e.order(i)[len(answers)])


def path(db, player, index):
    """One trajectory in play order. The step field counts completed turns from one."""
    if player not in ARMS or type(index) is not int or not 0 <= index < e.N:
        raise ValueError("Use a recorded player and an index from 0 through 119")
    start = (ARMS.index(player) * e.N + index) * e.MOVES
    rows = [
        x for b in db.batches("turns", "paths", offset=start, take=e.MOVES) for x in b.to_pylist()
    ]
    if len(rows) != e.MOVES:
        raise ValueError("Incomplete trajectory")
    for j, item in enumerate(rows):
        expect(item, index=index, player=player, step=j + 1)
    return rows


def equal(a, b):
    if d.encode(a) != d.encode(b):
        raise ValueError("Reconstructed record differs")


def verify_table(db, kind, split, expected):
    for item, other in zip(joined.rows(db, kind, split), expected, strict=True):
        equal(item, other)


def turns(original, answers, measurements, layout):
    estimates = grade.measure("coarse", measurements)
    rejected = set(layout["invalid"])
    old = set(layout["historical"])
    for player in ARMS:
        schedule = answers["frames"][player]
        visible = [e.queries(original, schedule[j], j, player) for j in range(e.MOVES)]
        for i, word in enumerate(original):
            for j, (x, y) in enumerate(e.order(i)):
                code = answers["actions"][player][j][i]
                before, after = schedule[j][i], schedule[j + 1][i]
                if after != d.complete(d.pattern(before, (x, y)), code):
                    raise ValueError("Recorded edit does not match the next rim")
                group = votes.key(j, player if j else votes.FIRST) if player in e.NEURAL else None
                a = grade.strengths("coarse", before, estimates, rejected)
                b = grade.strengths("coarse", after, estimates, rejected)
                yield dict(
                    player=player,
                    index=i,
                    initial=word,
                    step=j + 1,
                    x=x,
                    y=y,
                    before=before,
                    visible=visible[j][i],
                    answer=code,
                    after=after,
                    changed=grade.digits(before, after),
                    model_group=group,
                    balanced=after not in rejected,
                    historical=after in old,
                    coarse_mask=b["mask"],
                    coarse_passes=b["robust"],
                    coarse_credit=b["credit"],
                    change=b["credit"] - a["credit"],
                )


def terminals(original, answers, results, layout):
    old = set(layout["historical"])
    denied = set(layout["invalid"])
    for player in e.JOINT:
        selection = results["nominations"].get(player)
        for i, score in enumerate(results["individual"]["fine"][player]):
            word = original[i] if player == e.INPUT else answers["frames"][player][-1][i]
            yield dict(
                player=player,
                index=i,
                drawing=word,
                balanced=word not in denied,
                historical=word in old,
                nominated=bool(selection and selection["wheel"] == word),
                mask=score["mask"],
                robust=score["robust"],
                credit=score["credit"],
                score=score["score"],
            )


def prompts(original, answers, encoding):
    for j, who in votes.groups(False):
        k = votes.key(j, who)
        player = "league" if j == 0 else who
        visible = e.queries(original, answers["frames"][player][j], j, player)
        for i, text in enumerate(visible):
            prompt, markers = p.question(text, encoding)
            yield dict(model_group=k, index=i, visible=text, prompt=prompt, markers=markers)


def logits(raw):
    if set(raw) != {votes.key(*pair) for pair in votes.groups(False)}:
        raise ValueError("Missing or duplicate neural contexts")
    for j, who in votes.groups(False):
        key = votes.key(j, who)
        values = votes.unpack(raw[key])
        for i in range(e.N):
            for model in votes.DESIGNERS:
                yield dict(
                    model_group=key, index=i, network=model, logits=values[model][i].tolist()
                )


def unpack(rows):
    """Reassemble each float32 matrix, including all unused counterfactual networks."""
    source = iter(rows)
    raw = {}
    for j, who in votes.groups(False):
        k = votes.key(j, who)
        values = {name: np.empty((e.N, votes.FEATURES), np.float32) for name in votes.DESIGNERS}
        for i in range(e.N):
            for name, v in values.items():
                row = next(source, None)
                if not row or len(row.get("logits", ())) != votes.FEATURES:
                    raise ValueError("Truncated model output")
                v[i] = row["logits"]
                equal(row, dict(model_group=k, index=i, network=name, logits=v[i].tolist()))
        raw[k] = votes.pack(values)
    if next(source, None) is not None:
        raise ValueError("Extra neural scores")
    return raw


def decisions(db, docs, original):
    a = docs["answers"]
    raw = unpack(joined.rows(db, "logits", "model"))
    # Pure numeric replay uses only the training coefficients and raw neural scores.
    rebuilt = votes.simulate(
        original, docs["tasks"]["model"], lambda j, who, _: raw[votes.key(j, who)]
    )
    expect(a, **rebuilt)
    verify_table(db, "prompts", "model", prompts(original, a, docs["encoding"]["encoding"]))
    return rebuilt["unique_model_prompts"]


def field_rows(mode, rows):
    for w, item in sorted(rows.items()):
        for name in f.PANELS[mode]:
            yield dict(step=name, **gear.screen(w, item[name]))


def recover_fields(mode, records, words):
    source = iter(records)
    out = {}
    for w in words:
        if w in out:
            raise ValueError("Repeated wheel")
        out[w] = {}
        for step in f.PANELS[mode]:
            row = next(source, None)
            if not row or row.get("step") != step or row.get("drawing") != w:
                raise ValueError("Wrong step or order")
            out[w][step] = gear.recover({k: v for k, v in row.items() if k != "step"})
    if next(source, None) is not None:
        raise ValueError("Extra simulated rim")
    return out


def readings(db, drawing, mode="coarse"):
    """Return all step records for one visited, balanced drawing. No interpolation."""
    if mode not in STAGES:
        raise ValueError("Choose coarse or fine")
    d.s.number(drawing)
    wanted = (r for r in joined.rows(db, "fields", mode) if r["drawing"] == drawing)
    rows = list(islice(wanted, len(f.PANELS[mode])))
    if not rows:
        raise KeyError((drawing, mode))
    return recover_fields(mode, rows, [drawing])[drawing]


def quality(db, drawing, mode="coarse"):
    """Recompute the 128-start score on one grid or on the intersection of two grids."""
    return f.quality(mode, readings(db, drawing, mode))


def fields(db, docs, original):
    layout, panels = {}, {}
    a = docs["answers"]
    for mode in STAGES:
        h = docs[mode]
        layout[mode] = h["layout"]
        words = f.verify_layout(mode, a, original, layout[mode])
        values = recover_fields(mode, joined.rows(db, "fields", mode), words)
        payload = {w: {s: r.pack() for s, r in row.items()} for w, row in values.items()}
        expect(h, payload=d.stamp(payload), summary=f.totals(mode, values))
        panels[mode] = values
    result = grade.grade(a, original, layout, panels)
    expect(docs["results"], **result)
    verify_table(db, "turns", "paths", turns(original, a, panels["coarse"], layout["coarse"]))
    verify_table(db, "scores", "terminal", terminals(original, a, result, layout["fine"]))
    return result


def groups(records, names, drawings, spec):
    """A finalist can have any number of edits, including a return to Uniform."""
    if sorted(drawings) != names:
        raise ValueError("Wrong finalists")
    rows = iter(records)
    out = []
    for key in direct.keys(names):
        block = list(islice(rows, 8))
        if len(block) != 8:
            raise ValueError("Incomplete contact group")
        saved = dict(
            key=list(key),
            records=[
                dict(drive=x["drive"], start=x["condition"], result=json.loads(x["record"]))
                for x in block
            ],
        )
        equal(block, list(audit.launches(saved, drawings[key[2]], spec)))
        out.append(saved)
    if next(rows, None) is not None:
        raise ValueError("Unexpected contact measurement")
    return out


def contact(db, docs, lab):
    h = docs["contact"]
    spec = docs["service"]
    ref = docs["original"]["drawings"][d.REFERENCE]
    audit.geometry(lab, ref, d.REFERENCE)
    for w, row in h["drawings"].items():
        audit.geometry(lab, row, w)
    old = groups(joined.rows(db, "launches", "reference"), [d.REFERENCE], {d.REFERENCE: ref}, spec)
    if d.stamp(old) != audit.REFERENCE_TRACES:
        raise ValueError("Reference motion does not match")
    base = audit.reference_band(ref, old, spec)
    fresh = groups(
        joined.rows(db, "launches", "final") if h["names"] else [], h["names"], h["drawings"], spec
    )
    bands = direct.join(h["drawings"], fresh, spec)
    result = direct.grade(base, bands, docs["results"])
    calls = sum(item["result"]["steps"] for group in fresh for item in group["records"])
    expect(
        h,
        **result,
        payload=d.stamp(fresh),
        steps=calls,
        recorded=len(fresh) * 8,
        repeated=len(fresh) * 8,
        reused=len(old) * 8,
    )
    return result["joint"]


def summary(docs):
    r = docs["results"]
    return dict(
        decisions=e.GAMES,
        players=list(ARMS),
        model_questions=MODELS,
        readouts=votes.CELLS,
        distinct_prompts=r["distinct_questions"],
        simulated=r["calls"],
        success=r["success"],
        terminal={
            k: {name: t[name] for name in ("credit", "robust", "distinct", "invalid")}
            for k, t in r["terminal"].items()
        },
        self_play_minus_local={
            k: r["contrasts"]["local"][k]
            for k in ("wins", "ties", "losses", "credit", "integer_limits")
        },
        nominees=r["direct"],
        joint=docs["contact"]["joint"],
        new=docs["contact"]["recorded"],
        reused=docs["contact"]["reused"],
    )


def replay(db):
    """Audit the episode, exact logits, five-brake trials and direct selection from tables."""
    docs, pins = joined.documents(db, PLANS)
    original = require(docs, pins)
    equal(db.counts, sizes(docs))
    verify_table(db, "starts", "settings", gear.starts())
    verify_table(db, "problems", "blind", e.material(original))
    unique = decisions(db, docs, original)
    result = fields(db, docs, original)
    actual = contact(db, docs, geometry(db))
    proof = summary(docs)
    expect(proof, distinct_prompts=unique, success=result["success"], joint=actual)
    return proof
