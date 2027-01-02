"""Reconstruct Fine Brakes from public Arrow tables without a checkout or model."""

from __future__ import annotations

from . import brake_replay as original
from . import drive_modes as motors
from . import fine_brakes as m
from . import survey_contact as contact

d, score, rows = m.d, m.score, m.joined.rows
fine, survey = m.comparison, m.survey
ref = d.REFERENCE
expect = original.expect
# Hash the selected 20 fs records, the random refinements with their control,
# and the union of the original and additional survey masks, respectively.
TEST_SCREEN = "b60dd04a989da14bfa2e480d32e891250c29a462fe909d6620035bf9e36476a3"
TEST_REFINED = "e14e8dc8a570ca4961dbc1bfa91ffeaa3d3682adaace21555455098ea05b9a0c"
SURVEY_REFINED = "9ccdbf4da97e9bc5ddf8239c118dc1b05559c567a9b6aa52022f05f3baa46649"


def check_fields(docs, pins):
    if (
        set(pins) != set(docs)
        or tuple(docs) != tuple(m.PLANS)
        or any(not d.fingerprint(p) for p in pins.values())
    ):
        raise ValueError("Expected ordered source documents and digests")

    def select(table):
        return {k: table[k] for k in m.game.PLANS}

    drafts = original.require(select(docs), select(pins))
    by_name = {}
    for key, value in m.PLANS.items():
        path = (
            "configs/" + value[6:] if value.startswith("rules-") else "reports/" + value
        ) + ".json"
        by_name[path] = pins[key]
        if "archive" in docs[key]:
            by_name[path + ".gz"] = docs[key]["archive"]
    for key, protocol in (
        ("random_rules", fine.PIN),
        ("motors", motors.PIN),
        ("survey_rules", survey.PIN),
    ):
        if pins[key] != protocol:
            raise ValueError("Changed study protocol")
        for name, source in docs[key]["sources"].items():
            if name.startswith(("configs/", "reports/")) and by_name.get(name) != source:
                raise ValueError("Mismatched historical source")
    plan = fine.schedule(drafts["test"], docs["votes"]["votes"]["test"])
    expect(
        docs["answers"],
        version="fine-cuts-choices-1",
        protocol=fine.PIN,
        players=list(m.ROLES),
        tasks=pins["tasks"],
        ballot=pins["votes"],
        design=pins["plan"],
        **plan,
    )
    expect(
        docs["random"],
        version="fine-cuts-1",
        protocol=fine.PIN,
        choices=pins["answers"],
        test=pins["test"],
        questions=480,
        unique=1092,
        launches=1399040,
        repeats=1399040,
    )
    expect(
        docs["modes"],
        version="drive-modes-1",
        rules=motors.PIN,
        ballot=pins["votes"],
        results=pins["results"],
        refinement=pins["random"],
        questions=480,
    )
    expect(
        docs["roster"],
        version="rim-survey-plan-1",
        protocol=survey.PIN,
        coarse=pins["repeat"],
        refined=pins["fine"],
        control=ref,
        new=1103,
        launches=1413120,
    )
    expect(
        docs["survey"],
        version="rim-survey-1",
        protocol=survey.PIN,
        plan=pins["roster"],
        prior=docs["fine"]["nominations"],
        recorded=1413120,
        repeated=1413120,
        reused=33280,
        control=1280,
    )
    return drafts


def require(docs, pins):
    drafts = check_fields(docs, pins)
    names = contact.roster(docs["survey"])
    if len(names) != 2:
        raise ValueError("Expected two new direct entries")
    expect(
        docs["finals"],
        version="survey-contact-1",
        protocol=survey.PIN,
        finalists=pins["survey"],
        prior=pins["direct"],
        previous=docs["survey"]["prior"],
        control=pins["original"],
        loads=list(d.loads.LOADS),
        names=names,
        nominations=docs["survey"]["nominations"],
        recorded=2560,
        repeated=2560,
        reused=1280,
    )
    return drafts


def compare(observed, expected):
    for a, b in zip(observed, expected, strict=True):
        if d.encode(a) != d.encode(b):
            raise ValueError("Changed record or order")


def split(pairs):
    coarse = {w: r.screen for w, r in pairs.items()}
    packed = {
        w: {k: v.pack() for k, v in zip(survey.FINE, r.steps[1:], strict=True)}
        for w, r in pairs.items()
    }
    return coarse, packed


def random_panel(db, docs, pairs, control):
    plan = docs["answers"]
    coarse, packed = split(pairs)
    packed[ref] = split({ref: control})[1][ref]
    if (
        d.stamp({k: r.pack() for k, r in coarse.items()}) != TEST_SCREEN
        or d.stamp(packed) != TEST_REFINED
    ):
        raise ValueError("Wrong submitted observations")
    compare(rows(db, "moves", "test"), m.moves(plan, pairs))
    result = fine.summarize(plan, coarse, packed)
    expect(docs["random"], **result)
    chosen = {
        key: [d.complete(row["draft"], row["choices"][key]) for row in plan["drawings"]]
        for key in m.ROLES
    }
    breakdown = {
        "20fs": motors.summaries(chosen, lambda w: motors.evidence(coarse[w]), "20fs"),
        "joint": motors.summaries(
            chosen, lambda w: motors.evidence(pairs[w].short, pairs[w].fine), "joint"
        ),
    }
    old = docs["results"]["panels"]["test"]
    motors.check(breakdown["20fs"], old["actors"], old["deltas"])
    for step, groups in breakdown.items():
        graded = result["scores"][step]
        motors.check(groups, graded["players"], graded["against"])
    expect(docs["modes"], fields=breakdown)


def repeat_panel(db, docs, pairs):
    plan = docs["roster"]
    coarse, packed = split(pairs)
    names = d.names(docs["plan"]["drafts"]["repeat"], "repeat")
    if set(names) != set(coarse) or d.stamp(packed) != SURVEY_REFINED:
        raise ValueError("Wrong repeat observations")
    expect(
        docs["repeat"],
        words=d.stamp(names),
        totals=score.summary(coarse),
        payload=d.stamp([[w, coarse[w].pack()] for w in names]),
    )
    choice = docs["votes"]["selected"]
    earlier = docs["selection"]
    expect(earlier, single=choice, **original.transfer.shortlist(coarse, choice["word"]))
    ranked = survey.baseline(coarse)
    order = {
        key: [w for w in ranked if len(original.transfer.edits(w)) == i]
        for key, i in (("single", 1), ("double", 2))
    }
    old = earlier["measure"]
    measure = [ref, *sorted(set(pairs) - set(old))]
    expect(plan, order=order, known=old, measure=measure)
    prior = {w: {s: score.Result.unpack(item) for s, item in packed[w].items()} for w in old}
    result = original.transfer.refinement(earlier, prior)
    expect(docs["fine"], **result, repeats=result["launches"])
    expect(
        docs["controls"]["wheels"][ref]["traces"],
        **result["tables"][ref]["traces"],
        **{"20fs": coarse[ref].trace},
    )
    raw = {w: packed[w] for w in measure}
    all_rows = survey.merged(plan, raw, prior)
    computed = survey.grade(docs["survey_rules"], plan, coarse, all_rows)
    expect(docs["survey"], payload=d.stamp(raw), **computed)
    labels = computed["prior"] | computed["nominations"]
    compare(rows(db, "ranking", "repeat"), m.rankings(order, computed["tables"], labels))
    for k, w in computed["limits"].items():
        if m.shortlist(db, int(k))["drawing"] != w:
            raise ValueError("Different shortlist winner")


def field_tables(db, docs):
    compare(rows(db, "starts", "settings"), m.game.starts())
    panels = {k: {p.drawing: p for p in m.pairs(db, k)} for k in m.COUNTS}
    if panels["test"].keys() & panels["repeat"].keys():
        raise ValueError("Expected separate field populations")
    repeat_panel(db, docs, panels["repeat"])
    random_panel(db, docs, panels["test"], panels["repeat"][ref])


def direct(db, docs, lab):
    original.contacts(db, docs, lab)
    first = docs["direct"]
    spec = docs["service"]
    drawing = docs["original"]["drawings"][ref]
    control = original.reconstruct(rows(db, "launches", "reference"), [ref], {ref: drawing}, spec)
    reference = original.reference_band(drawing, control, spec)
    old = original.reconstruct(
        rows(db, "launches", "final"), first["names"], first["drawings"], spec
    )
    prior = original.physical.join(first["drawings"], old, spec)
    final = docs["finals"]
    for w, x in final["drawings"].items():
        original.geometry(lab, x, w)
    observed = original.reconstruct(
        rows(db, "launches", "survey"), final["names"], final["drawings"], spec
    )
    fresh = contact.join(final["drawings"], observed, spec)
    checked = contact.grade(reference, prior, fresh, docs["survey"])
    total = sum(r["result"]["steps"] for batch in observed for r in batch["records"])
    expect(final, **checked, payload=d.stamp(observed), steps=total)
    if d.encode(m.transfer(db)) != d.encode(transfer(docs)):
        raise ValueError("Different start transition under direct contact")


def transfer(docs):
    labels = {"uniform": ref, **docs["survey"]["prior"], **docs["survey"]["nominations"]}
    profiles = docs["direct"]["profiles"] | docs["finals"]["profiles"]
    if len(labels) != 5 or set(profiles) != set(labels.values()):
        raise ValueError("Missing direct profiles")
    result = {}
    for name, w in labels.items():
        early = int(docs["survey"]["tables"][w]["mask"], 16)
        late = int(profiles[w]["mask"], 16)

        def keys(mask):
            return {j for j in range(128) if mask >> j & 1}

        a, b = keys(early), keys(late)
        result[name] = dict(
            drawing=w,
            field=len(a),
            direct=len(b),
            shared=len(a & b),
            gained=sorted(b - a),
            lost=sorted(a - b),
        )
    return result


def summary(docs):
    return dict(
        questions=480,
        answers=1920,
        transitions=transfer(docs),
        designs=2221,
        launches=4264320,
        direct=6400,
        original=docs["random"]["original"],
        primary=docs["random"]["primary"],
        resampling=docs["random"]["sensitivity"]["joint"]["sha256"],
        entries=docs["survey"]["prior"] | docs["survey"]["nominations"],
        overlap=docs["survey"]["top24_overlap"],
        outside=docs["survey"]["strict_outside"],
        joint=docs["direct"]["joint"] | docs["finals"]["joint"],
    )


def run(db):
    docs, pins = m.joined.documents(db, m.PLANS)
    require(docs, pins)
    lab = m.game.geometry(db)
    lab.verify()
    field_tables(db, docs)
    direct(db, docs, lab)
    return summary(docs)
