"""Replay a preparation and 88 fixed-mass repairs on one gear that missed a return."""

from __future__ import annotations

import json

from . import load_tables as joined
from . import prepared_gears as pre
from . import return_scores as score
from . import rim_limits as old

task, st, service = score.task, joined.st, score.s
NAME = "gear-recovery"
DIRECTORY = joined.root(NAME)
STUDIES = ("untreated", "prepared", "screen", "repaired")
PLANS = dict(
    opposed="opposed-loads-plan",
    paths="load-paths-plan",
    service="service-loads-plan",
    before="service-loads",
    preparation="rules-prepared-gears",
    drawing="return-exchange-plan",
    original="exchange-choices",
    players="return-exchange-choices",
    screen="return-exchange-screen",
)


def counts(n):
    if type(n) is not int or not 4 <= n <= 7:
        raise ValueError("Expected the four submitted repairs and up to three follow-ups")
    return dict(
        plans=dict(settings=len(PLANS)),
        rotors=dict(geometry=93),
        trades=dict(screen=88),
        trials=dict(untreated=12, prepared=12, screen=88, repaired=3 * n),
        loads=dict(untreated=96, prepared=96, screen=88, repaired=24 * n),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need the trusted Gear Recovery manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts["trials"]["repaired"] // 3
    limits = dict(untreated=204, prepared=204, screen=264, repaired=51 * n)
    if (
        {k: v for k, v in db.counts.items() if k != "states"} != counts(n)
        or set(db.counts["states"]) != set(limits)
        or any(
            type(k) is not int or not 1 <= k <= limits[key]
            for key, k in db.counts["states"].items()
        )
    ):
        raise ValueError("Different gear or measurement inventory")
    return db


def check_inputs(docs, pins):
    cfg, prior, offer, players = (docs[k] for k in ("preparation", "before", "drawing", "players"))
    if (
        pre.eligible(prior) != cfg["bodies"]
        or cfg["bodies"]["primary"] != task.PARENT
        or cfg["inputs"]["reports/service-loads.json"] != pins["before"]
        or cfg["inputs"]["reports/service-loads-plan.json"] != pins["service"]
        or docs["paths"]["parent"] != pins["opposed"]
        or docs["service"]["controls"] != pins["opposed"]
        or docs["service"]["nominees"] != pins["paths"]
        or prior["plan"] != pins["service"]
        or docs["service"]["torques"] != task.LEVELS
        or players["control"] != pins["original"]
        or players["inventory"] != pins["drawing"]
        or players["protocol"] != task.RULES
        or players["fit"] != docs["original"]["fit"]
    ):
        raise ValueError("Changed geometry, starting measurements or model")
    task.identify(prior)
    row = task.inspect(offer)
    expected = task.nominate(row, docs["original"]["linear"], players["scores"])
    if any(task.game.canonical(players[k]) != task.game.canonical(x) for k, x in expected.items()):
        raise ValueError("Changed vote or control")
    if players["unique"] != [6, 51, 55, 63]:
        raise ValueError("Different original nominations")


def plans(db):
    docs, pins = joined.documents(db, PLANS)
    check_inputs(docs, pins)
    first = docs["screen"]
    if (
        first["players"] != pins["players"]
        or first["inventory"] != pins["drawing"]
        or first["rules"] != task.RULES
        or first["service"] != pins["service"]
        or counts(len(first["finalists"]))["trials"] != db.counts["trials"]
    ):
        raise ValueError("Mismatched screen or follow-up")
    return docs, pins


def proposals(docs):
    """Physical paths and initial nominations. Exclude any measurement-based selections."""
    plan, players = docs["drawing"], docs["players"]
    row = task.inspect(plan)
    for i, child in enumerate(plan["children"]):
        x, y = task.game.exchange(row, i)

        def selected(view, i=i):
            return sorted(k for k, j in players[view]["moves"].items() if j == i)

        yield dict(
            move=i,
            gear=child["carbon_sha256"],
            cut=list(x),
            fill=list(y),
            k_A2=child["k_A2"],
            submitted=selected("primary"),
            reversed=selected("reversed"),
        )


def trades(db):
    docs, _ = plans(db)
    for record, expected in zip(joined.rows(db, "trades", "screen"), proposals(docs), strict=True):
        if record != expected:
            raise ValueError("Wrong ordered trades")
        yield record


def assignment(study, docs, pins):
    if study not in STUDIES:
        raise ValueError("Unknown trial group")
    if study in STUDIES[:2]:
        gears = {
            w: docs["before"]["bodies"][w]["mass_mDa"]
            for w in docs["preparation"]["bodies"].values()
        }
        signature = pins["service" if study == "untreated" else "preparation"]
    else:
        subset = range(task.TOTAL) if study == "screen" else docs["screen"]["finalists"]
        gears = {score.name(docs["drawing"], i): task.MASS for i in subset}
        signature = pins["players" if study == "screen" else "screen"]
    levels = (score.LEVEL,) if study == "screen" else service.LEVELS
    return levels, gears, signature


def trials(db, study):
    levels, gears, signature = assignment(study, *plans(db))
    for item in joined.trials(db, study, levels, gears, 3 if study == "screen" else 17):
        record = json.loads(item["record_json"])
        if record["plan"] != signature or record["magnitude"] != task.LEVELS[item["level"]]:
            raise ValueError("Unexpected study or trial")
        yield item


def records(db, study):
    raw = {}
    for row in trials(db, study):
        dest = raw if study == "screen" else raw.setdefault(row["level"], {})
        dest[row["gear"]] = json.loads(row["record_json"])
    return raw


def original(docs, pins, raw):
    """Regrade the 96 original cycles before using their release coordinates."""
    before = docs["before"]
    op = docs["opposed"]
    info = docs["service"]
    levels, gears, signature = assignment("untreated", docs, pins)
    if set(raw) != set(levels) or any(set(rows) != set(gears) for rows in raw.values()):
        raise ValueError("Missing baselines")
    for name, mass in gears.items():
        profile = info["profiles"][name]
        if mass != profile["mass_mDa"]:
            raise ValueError("Baseline mass mismatch")
        entries = {}
        for key in levels:
            item = raw[key][name]
            if (
                item["name"] != name
                or item["level"] != key
                or item["plan"] != signature
                or item["zero"] != raw["low"][name]["zero"]
            ):
                raise ValueError("Wrong baseline")
            entries[key] = service.evaluate(
                item, task.LEVELS[key], profile, op["fields"], op["limits"]
            )
        body = service.group(entries, task.LEVELS)
        if any(v != before["bodies"][name][k] for k, v in body.items()):
            raise ValueError("New baseline results")
    return pre.origins(docs["preparation"], before, raw, op["limits"])


def screen(docs, pins, raw):
    drawing = docs["drawing"]
    op = docs["opposed"]
    profiles = {
        k["carbon_sha256"]: score.profile(k, docs["service"]["calibration"])
        for k in drawing["children"]
    }
    first = score.screen(
        drawing, docs["players"], pins["players"], profiles, raw, op["fields"], op["limits"]
    )
    if any(docs["screen"][k] != v for k, v in first.items()):
        raise ValueError("Different screening result or follow-up")
    return first, {
        key: profiles[key] for key in (score.name(drawing, i) for i in first["finalists"])
    }


def calculate(docs, pins, raw):
    check_inputs(docs, pins)
    if set(raw) != set(STUDIES):
        raise ValueError("Missing service panel")
    op = docs["opposed"]
    fields, limits = op["fields"], op["limits"]
    starts = original(docs, pins, raw["untreated"])
    prepared = pre.score(
        docs["preparation"],
        pins["preparation"],
        docs["before"],
        starts,
        docs["service"],
        fields,
        limits,
        raw["prepared"],
    )
    first, profiles = screen(docs, pins, raw["screen"])
    final = score.complete(
        docs["drawing"],
        first,
        raw["screen"],
        docs["before"],
        pins["screen"],
        profiles,
        raw["repaired"],
        fields,
        limits,
    )
    return dict(untreated=docs["before"], prepared=prepared, screen=first, repaired=final)


def loads(study, docs, raw, graded):
    if study == "screen":
        values = {score.name(docs["drawing"], i): z for i, z in enumerate(graded["readings"])}
        for gear in sorted(values):
            z = values[gear]
            yield old.row(gear, score.LEVEL, score.PAIR, z["load"], old.op.layout(score.PAIR), z)
        return
    if study == "prepared":
        graded = dict(bodies={v["name"]: v for v in graded["results"].values()})
    if study == "repaired":
        graded = dict(bodies={v["carbon_sha256"]: v for v in graded["bodies"].values()})
    yield from old.load_rows("service", docs, raw, graded)


def grade(db):
    docs, pins = plans(db)
    if len(list(trades(db))) != task.TOTAL:
        raise ValueError("Missing nominations")
    raw = {k: records(db, k) for k in STUDIES}
    result = calculate(docs, pins, raw)
    for k in STUDIES:
        joined.loads(db, k, loads(k, docs, raw[k], result[k]))
    return result


def sequence(study, doc):
    if study not in STUDIES:
        raise ValueError("Unknown load study")
    if study != "screen":
        yield from st.sequence("service", doc)
        return
    key = score.TAG
    if set(doc["loads"]) != {key} or doc["level"] != score.LEVEL or doc["magnitude"] != score.N:
        raise ValueError("Expected only the missed cycle")
    item = doc["loads"][key]
    w = old.op.layout(score.PAIR)
    yield "zero", "zero", None, None, doc["zero"]
    yield key, "load", "zero", w, item
    if item["release"] is not None:
        yield key + ".off", "release", key, w, item["release"]


def screened(trial, rotor, states):
    """Check one negative pulse directly. No placeholders for missing axes."""
    if (
        trial["study"] != "screen"
        or trial["level"] != score.LEVEL
        or trial["gear"] != rotor["gear"]
        or trial["drawing"] != rotor["drawing"]
        or old.signals.identity(rotor) != rotor["drawing"]
        or trial["pair_mDa"] != rotor["pair_mDa"]
        or trial["pair_mDa"] != task.MASS
    ):
        raise ValueError("Different edited geometry")
    z, x = st.atoms.numbers_and_positions(rotor)
    doc = json.loads(trial["record_json"])
    it = iter(states)
    seen = {}
    for key, phase, base, w, item in sequence("screen", doc):
        obs = item["record"]
        if obs is None:
            continue
        row = next(it, None)
        if (
            row is None
            or any(row[k] != trial[k] for k in ("gear", "level", "drawing"))
            or row["step"] != key
            or row["phase"] != phase
            or row["state_sha256"] != obs["state_sha256"]
            or (base is not None and base not in seen)
            or obs["nominal_pN_nm"] != (-score.N if phase == "load" else 0)
        ):
            raise ValueError("Wrong force or start for screened trial")
        data = st.atoms.array(len(z), st.atoms.packed(row), obs["state_sha256"])
        if phase == "zero":
            proof = st.free_states.compare(z, x, 0, obs, data, data[:, :3])
            initial = data
        else:
            initial, first = seen["zero"]
            if phase == "load":
                proof = service.check(z, x, w, initial, data, obs)
            else:
                trigger, on = seen[base]
                measured = st.ss.check(z, x, w, trigger[:, :3], data, obs)
                proof = st.ss.off(z, initial, trigger, data, first, on, obs, measured, w, x)
        old.signals.compare(item["audit"], proof)
        seen[key] = (data, obs)
        yield st.Point(rotor, key, phase, obs, data, w, initial)
    if len(seen) != trial["saved"] or next(it, None) is not None:
        raise ValueError("Wrong number of states")


def points(db, trial, *, stock=None):
    stage = trial["study"]
    if stage not in STUDIES:
        raise ValueError("Unknown group")
    if stage == "screen":
        if stock is None:
            stock = st.inventory(db)
        yield from screened(trial, stock[trial["gear"]], joined.slice_rows(db, trial))
    else:
        yield from joined.endpoints(db, trial, "service", stock)
