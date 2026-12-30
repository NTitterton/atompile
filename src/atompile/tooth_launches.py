"""Replay a masked tooth search and regrade every launch at two integration steps."""

from __future__ import annotations

import hashlib
import json
from itertools import groupby

import numpy as np

from . import load_tables as joined
from . import motion_search as game
from . import motion_trials as trial
from . import whole_pattern

old, pilot = trial.old, trial.pilot
NAME = "tooth-launches"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    service="rules-five-loads",
    index="rules-indexed-motion",
    rules="rules-motion-search",
    excluded="pattern-inputs",
    designs="tooth-patterns",
    original="tooth-motion",
    score="mixed-results",
    fields="indexed-fields",
    coarse="indexed-motion-pilot",
    short="indexed-refinement",
    fixed="reversible-teeth-plan",
    choices="motion-proposals",
    fresh="motion-trials",
)
GRIDS = (*pilot.SETTINGS, "matched")
SPLITS = ("earlier", "new")
COUNTS = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=17),
    estimates=dict(pilot=5 * 9 * 128),
    masks=dict(search=sum(game.BUDGET)),
    launches=dict(earlier=2560, new=1536),
    paired=dict(earlier=1280, new=768),
)


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted tooth launch manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Wrong launch inventory")
    return db


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def check(d, h):
    known = d["index"]["control"]
    a, b = d["choices"], d["rules"]
    if (
        known != old.validate(d["designs"], d["service"])[:-1]
        or len(known) != 9
        or d["index"]["patterns"] != h["designs"]
        or d["index"]["launches"] != h["original"]
        or d["index"]["comparison"] != h["score"]
        or d["original"]["patterns"] != h["designs"]
        or d["original"]["service"] != h["service"]
        or d["score"]["motion_report"] != h["original"]
        or d["fields"]["rules"] != h["index"]
        or d["coarse"]["measurements"] != h["original"]
        or d["coarse"]["rules"] != h["index"]
        or d["coarse"]["fields"] != h["fields"]
        or d["short"]["fields"] != h["fields"]
        or d["short"]["pilot"] != h["coarse"]
        or d["short"]["patterns"] != known
        or d["coarse"]["patterns"] != known
        or d["coarse"]["columns"] != list(pilot.COLUMNS)
        or b["fields"] != h["fields"]
        or b["prior"] != h["fixed"]
        or b["pilot"] != h["coarse"]
        or b["refinement"] != h["short"]
        or b["stationary"] != game.STATIC
        or b["stages"] != list(game.SETTINGS)
        or b["budgets"] != list(game.BUDGET)
        or b["seed"] != game.SEED
        or (b["initial"], b["generations"], b["width"]) != (game.INITIAL, game.ROUNDS, game.BATCH)
        or b["short_budget"] != list(game.PERIOD_KEEP)
        or b["reserve"] != dict(gap=game.GAP, support_nN=game.SUPPORT, late=list(game.LATE))
        or b["intervals_fs"] != [40, 20, 5, 1.25]
        or b["grids"] != [[4, 5], [2, 2], [1, 1], [1, 1]]
        or b["nominations"] != ["primary", "period-four", "reverse", "reserve"]
        or a["controls"] != known
        or a["protocol"] != h["rules"]
        or a["fields"] != h["fields"]
        or a["estimates"] != sum(game.BUDGET) * game.N
        or a["seed"] != game.SEED
        or set(a["drawings"]) != set(a["roles"].values())
        or len(a["drawings"]) != 6
        or set(a["drawings"]) & set(d["original"]["names"])
    ):
        raise ValueError("Incompatible selection ledger")
    if "fresh" in d:
        q = d["fresh"]
        if (
            q["selection"] != h["choices"]
            or q["reference"] != h["original"]
            or q["roles"] != a["roles"]
            or q["reference_pattern"] != trial.REFERENCE
            or q["names"] != sorted(a["drawings"])
        ):
            raise ValueError("Wrong direct panel")
    whole_pattern.balance(d["excluded"]["drift_ids"])


def plans(db):
    d, h = joined.documents(db, PLANS)
    check(d, h)
    return d


def drawings(d, part):
    if part not in SPLITS:
        raise ValueError("Select earlier or new")
    if part == "new":
        return d["choices"]["drawings"]
    return {
        k: d["designs"]["drawings"][k]["drawing"] for k in old.validate(d["designs"], d["service"])
    }


def signature(r):
    """The assembly hashes use i16 elements, f64 local positions and i64 bonds."""
    h = hashlib.sha256()
    z, x = joined.st.atoms.numbers_and_positions(r)
    edges = np.asarray(r["bond_index"])
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or not len(edges)
        or edges.dtype.kind not in "iu"
        or np.any(edges[:, 0] == edges[:, 1])
        or edges.min() < 0
        or edges.max() >= len(z)
    ):
        raise ValueError("Invalid bond references")
    for a, kind in ((z, "<i2"), (x, "<f8"), (edges, "<i8")):
        h.update(np.ascontiguousarray(a, dtype=kind).tobytes())
    return h.hexdigest()


def inventory(db, d=None):
    if d is None:
        d = plans(db)
    index = {k: v for part in SPLITS for k, v in drawings(d, part).items()}
    driver = index[trial.REFERENCE]
    items = {}
    for r in joined.rows(db, "rotors", "geometry"):
        name = r["gear"]
        if name in items or (name != "S8" and name not in index) or signature(r) != r["sha256"]:
            raise ValueError("Invalid rotor")
        spec, field = (driver, "driver") if name == "S8" else (index[name], "follower")
        if r["sha256"] != spec[field] or spec[field + "_atoms"] != len(r["atomic_numbers"]):
            raise ValueError("Changed drawing")
        items[name] = r
    if set(items) != {"S8", *index}:
        raise ValueError("Missing drawing")
    drive = joined.st.mass(np.array(items["S8"]["atomic_numbers"]))
    for name, spec in index.items():
        part = items[name]
        if (
            spec["name"] != name
            or spec["driver"] != driver["driver"]
            or drive + joined.st.mass(np.array(part["atomic_numbers"])) != spec["mass_mDa"]
        ):
            raise ValueError("Different pair mass or driver")
    return items


def forecasts(db):
    """Read every observed search mask. Missing refinements stay absent."""
    for v in joined.rows(db, "masks", "search"):
        code = v["word"]
        game.number(code)
        q = game.Outcome.unpack([v[k] for k in ("passed", "reserve", "trace")])
        if (
            type(v["batch"]) is not int
            or not 0 <= v["batch"] < game.ROUNDS + 4
            or v["count"] != q.passed.bit_count()
            or v["grid"] != game.SETTINGS[max(0, v["batch"] - game.ROUNDS)]
        ):
            raise ValueError("Changed forecast")
        yield v


def ledger(db):
    result = []
    for k, rows in groupby(forecasts(db), key=lambda v: v["batch"]):
        if k != len(result):
            raise ValueError("Unexpected batch")
        block = []
        for i, r in enumerate(rows):
            if r["index"] != i:
                raise ValueError("Unexpected order in batch")
            block.append([r["word"], [r["passed"], r["reserve"], r["trace"]]])
        result.append(block)
    return result


def selection(d, log):
    """Rebuild the changes of generation, every elimination and the final nominations."""
    known = d["index"]["control"]
    pool, roles, rounds = game.replay(log, known, whole_pattern.balance(d["excluded"]["drift_ids"]))
    saved = {
        k: dict(
            scores=game.summaries(v),
            masks={t: a.pack() for t, a in zip(game.SETTINGS, v, strict=True)},
        )
        for k, v in pool.items()
    }
    sel = d["choices"]
    if roles != sel["roles"] or saved != sel["final"] or rounds != sel["rounds"]:
        raise ValueError("Different winners")
    return pool, roles


def predictions(pool, names):
    result = {}
    for name in names:
        values = {k: game.flags(v.passed) for k, v in zip(game.SETTINGS, pool[name], strict=True)}
        result[name] = dict(**values, paired=values["short_step"] & values["matched"])
    return result


def pilot_rows(d, data):
    known = d["index"]["control"]
    for grid in GRIDS:
        rows = np.asarray(data[grid], dtype="<f8")
        expected = d["short"]["hashes"] if grid == "matched" else d["coarse"]["hashes"][grid]
        if (
            rows.shape != (9, 128, len(pilot.COLUMNS))
            or hashlib.sha256(rows.tobytes()).hexdigest() != expected
        ):
            raise ValueError("Unexpected pilot estimates")
        for word, x in zip(known, rows, strict=True):
            ok = pilot.admitted(x)
            for i, v in enumerate(x):
                j, motor, start = pilot.start(i)
                yield dict(
                    grid=grid,
                    word=word,
                    code=i,
                    opening=j,
                    motor=motor,
                    start=start,
                    passed=bool(ok[i]),
                    readings=v.tolist(),
                )


def calibration(db, d, pool):
    data = {k: np.empty((9, 128, len(pilot.COLUMNS)), dtype="<f8") for k in GRIDS}
    controls = d["index"]["control"]
    stream = iter(joined.rows(db, "estimates", "pilot"))
    for grid in GRIDS:
        for j, word in enumerate(controls):
            for i in range(128):
                v = next(stream, None)
                if v is None or (v["grid"], v["word"], v["code"]) != (grid, word, i):
                    raise ValueError("Changed pilot order")
                data[grid][j, i] = v["readings"]
            if (
                grid in game.SETTINGS
                and game.tally(data[grid][j]) != pool[word][game.SETTINGS.index(grid)]
            ):
                raise ValueError("Control no longer matches search")
    if next(stream, None) is not None:
        raise ValueError("Trailing estimates")
    if any(
        a != b
        for a, b in zip(pilot_rows(d, data), joined.rows(db, "estimates", "pilot"), strict=True)
    ):
        raise ValueError("Changed observation label")
    return data


def key_data(code):
    opening, motor, start = pilot.start(code)
    tooth, register, clock = old.indices(opening)
    return dict(
        code=code,
        opening=opening,
        motor=motor,
        start=start,
        tooth=tooth,
        register=register,
        clock=clock,
    )


def verified(d, part, raw):
    """Require the original byte-identical groups and recompute all individual grades."""
    doc = d[{"earlier": "original", "new": "fresh"}[part]]
    count = COUNTS["launches"][part]
    if (
        doc["names"] != sorted(drawings(d, part))
        or doc["recorded"] != count
        or doc["repeated"] != count
        or doc["steps"] != sum(v["result"]["steps"] for r in raw for v in r["records"])
        or hashlib.sha256(encode(raw).encode()).hexdigest() != doc["payload"]
    ):
        raise ValueError("Changed launch observations")
    if part == "earlier":
        before = old.report(d["designs"], d["service"], raw)
        if any(d["score"][k] != v for k, v in before.items()):
            raise ValueError("Different development score")
        return old.unpack(d["designs"], d["service"], raw)
    return trial.matrix(drawings(d, part), d["service"], raw)


def start_rows(raw, hits):
    for row in raw:
        dt, j, k = row["key"]
        for r, record in enumerate(row["records"]):
            code = 8 * j + r
            key = pilot.start(code)
            x = hits[k][dt][key]
            y = record["result"]
            yield dict(
                word=k,
                panel=dt,
                **key_data(code),
                status=x["status"],
                passed=x["ok"],
                motion_ok=x["passed"],
                energy_limit=x["blocked"],
                failed=x["rejected"],
                mean_torque_pN_nm=x["mean_torque_pN_nm"],
                supply_eV=x["supply_eV"],
                steps=y["steps"],
                result_json=encode(y),
            )


def attempts(db, part):
    if part not in SPLITS:
        raise ValueError("Select earlier or new")
    yield from joined.rows(db, "launches", part)


def ungroup(d, part, records):
    groups = []
    it = iter(records)
    for level, j, k in old.cases(sorted(drawings(d, part))):
        row = []
        for code in range(8 * j, 8 * j + 8):
            v = next(it, None)
            identity = key_data(code)
            if (
                v is None
                or v["word"] != k
                or v["panel"] != level
                or any(v[a] != b for a, b in identity.items())
            ):
                raise ValueError("Changed order or starting pair")
            row.append(
                dict(drive=v["motor"], start=v["start"], result=json.loads(v["result_json"]))
            )
        groups.append(dict(key=[level, j, k], records=row))
    if next(it, None) is not None:
        raise ValueError("Unexpected launch")
    return groups


def decisions(d, part, hits, original):
    before = trial.matched(original[trial.REFERENCE])
    for word in sorted(drawings(d, part)):
        actual = trial.matched(hits[word])
        for code in range(game.N):
            a, b = (hits[word][step][pilot.start(code)] for step in old.PANELS)
            yield dict(
                word=word,
                **key_data(code),
                first=a["ok"],
                fine=b["ok"],
                passed=bool(actual[code]),
                reference=bool(before[code]),
                change=int(actual[code]) - int(before[code]),
                lower_pN_nm=min(a["mean_torque_pN_nm"], b["mean_torque_pN_nm"])
                if actual[code]
                else None,
            )


def paired(db, part="new"):
    """One row per launch condition, retaining the two separate pass flags."""
    if part not in SPLITS:
        raise ValueError("Select earlier or new")
    yield from joined.rows(db, "paired", part)


def grade(d, pool, earlier, fresh):
    pred = predictions(pool, drawings(d, "new"))
    outcome = trial.outcomes(earlier, fresh, d["choices"]["roles"]["primary"], pred)
    outcome["reference_pattern"] = outcome.pop("reference")
    if (
        any(d["fresh"][k] != v for k, v in outcome.items())
        or (outcome["primary"]["change"] > 0) != d["fresh"]["improved"]
    ):
        raise ValueError("Changed direct score")
    return outcome


def audit_pilot(d, data, groups):
    """Check each cross-tab against the same decisions at all 1,152 control starts."""
    names = d["index"]["control"]
    truth = pilot.truth(d["designs"], d["service"], groups, names)
    first = pilot.report({k: data[k] for k in pilot.SETTINGS}, truth, names)
    short = d["short"]["results"]
    if (
        first != d["coarse"]["results"]
        or pilot.compare(data["matched"], truth, names) != short["finer"]
    ):
        raise ValueError("Different calibration")
    exact, fine = (np.array(truth[0][name]) for name in old.PANELS)
    a, b = pilot.labels(data["short_step"]), pilot.labels(data["matched"])
    target, estimate = exact & fine, a & b
    for motor in pilot.MOTORS:
        mask = np.array([motor in ("both", pilot.start(i)[1]) for i in range(game.N)])
        answers = dict(
            combined=(target, estimate),
            original=(target, a),
            shorter=(target, b),
            at_five=(exact, a),
            at_finer=(fine, b),
            disagreement=(a, b),
        )
        rows = {k: pilot.confusion(x[:, mask], y[:, mask]) for k, (x, y) in answers.items()}
        rows["individual"] = {
            w: pilot.confusion(target[i, mask], estimate[i, mask]) for i, w in enumerate(names)
        }
        if rows != short["paired"][motor]:
            raise ValueError("Different pilot pairs")


def replay(db):
    """Regenerate the population and compare the six submitted gears on all starts."""
    d = plans(db)
    pool, _ = selection(d, ledger(db))
    data = calibration(db, d, pool)
    hits = {}
    for part in SPLITS:
        rows = list(attempts(db, part))
        groups = ungroup(d, part, rows)
        hits[part] = verified(d, part, groups)
        if rows != list(start_rows(groups, hits[part])) or list(paired(db, part)) != list(
            decisions(d, part, hits[part], hits["earlier"])
        ):
            raise ValueError("Different motion labels")
        if part == "earlier":
            audit_pilot(d, data, groups)
    return grade(d, pool, hits["earlier"], hits["new"])
