"""Replay close contacts and forecast decisions for a three-tooth intervention.

Each background supplies every triple. Rows in both instruction modes concern
the same machines. Only the 24 triples absent from the examples are primary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import contact_checks as contacts
from . import tooth_forecasts as grades
from . import tooth_grades as queries
from .fetch import digest

rules = queries.experiment
d, paired, joined = queries.d, queries.paired, contacts.joined
bt, geometry, expect = contacts.bt, contacts.geometry, contacts.expect
NAME = "triple-starts"
DIRECTORY = joined.root(NAME)
PLANS = {
    "recipe": "tooth-recipe",
    "service": "rules-five-loads",
    "earlier": "opposite-teeth",
    "fit": "brake-fit",
    "rules": "rules-three-neighbors",
    "method": "rules-tooth-grades",
    "plan": "three-neighbors-plan",
    "tokens": "tooth-prompts",
    "choices": "tooth-forecasts",
    "trials": "three-neighbors",
    "result": "tooth-grades",
}
COUNT = {
    "plans": {"settings": len(PLANS)},
    "rotors": {"geometry": 2},
    "cuts": {"geometry": 1},
    "wheels": {"geometry": 512},
    "starts": {"settings": 1},
    "examples": {"history": 24},
    "questions": dict.fromkeys(queries.MODES, 384),
    "logits": dict.fromkeys(queries.MODES, 3840),
    "launches": {"measured": 3072},
    "grades": {"held": 1152, "shown": 384},
}


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNT, {})


def questions(db, mode="examples"):
    """Prompts and their sixteen continuations in presentation order, without target labels."""
    if mode not in queries.MODES:
        raise ValueError("Expected examples or rule")
    yield from joined.rows(db, "questions", mode)


def decisions(db, part="held"):
    """One physical case, both grids and all filed forecasts. Positions are zero-based."""
    if part not in COUNT["grades"]:
        raise ValueError("Expected held or shown triples")
    yield from joined.rows(db, "grades", part)


def require(docs, pins):
    if tuple(docs) != tuple(PLANS) or tuple(pins) != tuple(PLANS):
        raise ValueError("Incomplete experiment")
    t = docs["trials"]
    q = docs["choices"]
    fit = docs["fit"]
    report = docs["result"]
    lock = docs["method"]["sources"]
    expected = dict(
        recipe=bt.PINS["recipe"],
        service=bt.PINS["service"],
        earlier=lock["reports/opposite-teeth.json"],
        fit=lock["reports/brake-fit.json"],
        rules=rules.PIN,
        method=queries.PIN,
        plan=report["plan"],
        tokens=q["job"]["tokens"],
        choices=report["forecasts"],
        trials=report["result"],
    )
    weights = {
        f"designer-{stage}-{seed}": fit["run"]["seeds"][str(seed)][stage]["adapters"]["designer"]
        for seed in queries.p.SEEDS
        for stage in queries.p.STAGES
    }
    if (
        any(pins[k] != v for k, v in expected.items())
        or docs["rules"]["sources"]["reports/opposite-teeth.json"] != pins["earlier"]
        or docs["earlier"]["archive"] != docs["rules"]["sources"]["reports/opposite-teeth.json.gz"]
        or docs["tokens"]["plan"] != pins["plan"]
        or docs["tokens"]["protocol"] != pins["method"]
        or q["job"]["plan"] != pins["plan"]
        or q["job"]["fit"] != pins["fit"]
        or q["job"]["weights"] != weights
        or q["job"]["protocol"] != pins["method"]
        or q["job"]["source"] != digest(Path(queries.__file__))
        or report["implementation"] != digest(Path(grades.__file__))
        or report["rules"] != pins["method"]
        or q["readouts"] != 245760
        or q["decisions"] != 12288
        or t["protocol"] != pins["rules"]
        or t["plan"] != pins["plan"]
        or t["repeated"] != 3072
        or t["recorded"] != 3072
        or t["kernels"] != docs["earlier"]["kernels"]
    ):
        raise ValueError("Different intervention, players or earlier launch settings")
    return rules.names(docs["plan"])


def examples(known):
    """Only historical labels. The earlier raw measurements are in Contact Checks."""
    if set(known) != set(queries.SUPPORT):
        raise ValueError("Bad supporting examples")
    for code in queries.SUPPORT:
        for rating, ok in zip(queries.LOADS, known[code], strict=True):
            if type(ok) is not bool:
                raise ValueError("Bad historical outcome")
            yield dict(cuts=code, brake_pN_nm=float(rating), passed=ok)


def history(rows):
    values = {code: [] for code in queries.SUPPORT}
    rows = list(rows)
    for row in rows:
        if row["cuts"] not in values:
            raise ValueError("Different supporting example")
        values[row["cuts"]].append(row["passed"])
    expect(rows, list(examples(values)))
    return values


def presentations(plan, known, pin):
    templates = grades.layout(plan)
    prompts = []
    result = []
    for i, form in enumerate(queries.FORMS):
        mode, j, brake, b, yes, order = form
        context, options = queries.question(form, templates[j], known)
        prompts.append((context, options))
        codes = [z.strip().removesuffix("=") for z in options]
        result.append(
            dict(
                prompt_id=i,
                background=j,
                brake_pN_nm=float(queries.LOADS[brake]),
                center=int(b),
                pass_digit=yes,
                order=order,
                mode=mode,
                context=context,
                options=options,
                drawings=[templates[j].replace("XYZ", code) for code in codes],
            )
        )
    if d.stamp(prompts) != pin:
        raise ValueError("Changed question content or support labels")
    return result


def digits(scores):
    if set(scores) != set(queries.DESIGNERS):
        raise ValueError("Need all designers")
    for i in range(len(queries.FORMS)):
        for k in queries.DESIGNERS:
            row = scores[k][i].reshape(16, 2)
            yield dict(prompt_id=i, player=k, zero=row[:, 0].tolist(), one=row[:, 1].tolist())


def restore(rows):
    scores = {k: np.empty((len(queries.FORMS), 16, 2), np.float32) for k in queries.DESIGNERS}
    schedule = ((i, k) for i in range(len(queries.FORMS)) for k in queries.DESIGNERS)
    for (i, k), row in zip(schedule, rows, strict=True):
        if row["prompt_id"] != i or row["player"] != k or type(row["prompt_id"]) is not int:
            raise ValueError("Mixed prompts or models")
        for j, digit in enumerate(("zero", "one")):
            z = np.asarray(row[digit], dtype=np.float64)
            if (
                z.shape != (16,)
                or not np.isfinite(z).all()
                or not np.array_equal(z, z.astype(np.float32))
            ):
                raise ValueError("Missing or lossy digit")
            scores[k][i, :, j] = z
    return {
        str(i): paired.pack(
            {
                k: v[i * queries.N : (i + 1) * queries.N].reshape(queries.N, 32)
                for k, v in scores.items()
            },
            queries.DESIGNERS,
            queries.N,
        )
        for i in range(queries.GROUPS)
    }


def forecasts(docs, raw):
    case = docs["choices"]
    scores = paired.verify(
        case["job"], docs["tokens"]["groups"], queries.DESIGNERS, raw, case["checks"]
    )
    expect(queries.forecast(scores), case["panels"])
    return scores


def cases(docs, records):
    """Make both panels directly comparable on the same wheel and brake."""
    plan = docs["plan"]
    forecasts = docs["choices"]
    outcomes, _ = grades.decisions(plan, records)
    for i, (w, rating) in enumerate(
        (w, r) for g in plan["words"] for w in g for r in rules.RATINGS
    ):
        labels = {t["key"][2]: t["ok"] for t in records[w] if t["key"][0] == rating}
        row = dict(
            case_id=i,
            background=i // 96,
            drawing=w,
            cuts=w[8:11],
            brake_pN_nm=float(rules.old.LOADS[rating]),
            pass_5fs=labels["5fs"],
            pass_1_25fs=labels["1.25fs"],
            passed=outcomes[i] == "1",
            prediction=rules.predict(w[8:11], rating),
        )
        for mode in queries.MODES:
            for name in queries.VOTES:
                panel = forecasts["panels"][name][mode]
                row[mode + "_" + name] = panel["answers"][i] == "1"
                row[mode + "_" + name + "_margin"] = panel["totals"][i]
        yield "shown" if w[8:11] in queries.SUPPORT else "held", row


def start():
    (row,) = (a for a in bt.gear.starts() if a["start"] == 3)
    expect(row, dict(start=3, opening=0, drive="speed", condition="cold_reverse"))
    return row


def wheels(lab, words):
    for w in words:
        f = lab.follower(w)
        mass = lab.driver.mass_mDa + f.mass_mDa
        if mass != d.loads.MASS:
            raise ValueError("Not an equal mass rim")
        moment, period = contacts.physical(f, w)
        yield dict(
            role="triple",
            drawing=w,
            driver=lab.driver.signature(),
            follower=f.signature(),
            atoms=len(f.numbers) + len(lab.driver.numbers),
            pair_mDa=mass,
            moment_Da_A2=moment,
            period=period,
        )


def schedule(words):
    for w in words:
        for i, _, t in rules.JOBS:
            yield w, 3, rules.old.LOADS[i], t


def launch(key, raw, near, moment, service):
    w, idx, rating, h = key
    if near is None:
        raise ValueError("Missing contact evidence")
    return contacts.variant(w, "triple", idx, rating, h, raw, moment, service, nearest=near)


def measurements(records, parts, service):
    """Losslessly wrap each of the six records per wheel with its physical conditions."""
    if set(records) != {a["drawing"] for a in parts}:
        raise ValueError("Missing wheel")
    for a in parts:
        w = a["drawing"]
        for key, r in zip(schedule([w]), records[w], strict=True):
            nearest = {k: r[k] for k in ("minimum", "closest", "variable_tooth")}
            expect(r["key"], [rules.old.LOADS.index(key[2]), 0, key[3]])
            yield launch(key, r["result"], nearest, a["moment_Da_A2"], service)


def recover(rows, parts, service):
    moments = {r["drawing"]: r["moment_Da_A2"] for r in parts}
    keys = list(schedule(moments))
    lookup = {}
    for key, row in zip(keys, rows, strict=True):
        raw, near = contacts.raw_item(row)
        expect(row, launch(key, raw, near, moments[key[0]], service))
        lookup[key] = row
    order = {"opposite": keys, "steps": [], "shared": []}
    return contacts.recover(order, lookup)["opposite"], lookup


def compare(docs, records):
    trials, plan = docs["trials"], docs["plan"]
    if d.stamp(records) != trials["payload"]:
        raise ValueError("Changed measurements")
    grades_by_setting = {
        (w, v["key"][0], v["key"][2]): v["ok"] for w, rows in records.items() for v in rows
    }
    experiment = rules.score(plan, grades_by_setting)
    result = grades.evaluate(plan, records, docs["choices"])
    for actual, original in ((experiment, trials), (result, docs["result"])):
        expect(actual, {k: original[k] for k in actual})
    return overview(docs)


def overview(docs):
    t, g = docs["trials"], docs["result"]
    return dict(
        wheels=512,
        launches=t["recorded"],
        nearest_by_tooth=t["nearest_by_tooth"],
        prompts=len(queries.FORMS),
        digits=docs["choices"]["readouts"],
        rule=t["counts"],
        steps_disagree=g["steps_disagree"],
        primary=g["primary"],
        reference=g["reference"],
    )


def replay(db):
    """Audit the public tables alone. No model, accelerator or dynamics engine required."""
    docs, pins = joined.documents(db, PLANS)
    words = require(docs, pins)
    lab = geometry(db)
    check = bt.verify_table
    check(db, "starts", "settings", [start()])
    parts = list(wheels(lab, words))
    check(db, "wheels", "geometry", parts)
    known = history(joined.rows(db, "examples", "history"))
    prompts = presentations(docs["plan"], known, docs["tokens"]["prompts"])
    for mode in queries.MODES:
        check(db, "questions", mode, (r for r in prompts if r["mode"] == mode))
    raw = restore(row for mode in queries.MODES for row in joined.rows(db, "logits", mode))
    forecasts(docs, raw)
    rows, lookup = recover(joined.rows(db, "launches", "measured"), parts, docs["service"])
    result = compare(docs, rows)
    expect(contacts.frames(lab, list(lookup), lookup), result["nearest_by_tooth"])
    for part in COUNT["grades"]:
        check(db, "grades", part, (r for tag, r in cases(docs, rows) if tag == part))
    return result
