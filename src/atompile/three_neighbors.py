"""Challenge a retrospective three-site rule on whole new sets of interventions."""

from __future__ import annotations

import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

from . import opposite_teeth as old
from . import reward_steps as current
from .fetch import digest

d = old.d
VERSION = "three-neighbors-1"
PIN = "c9d77b6c5acb11193f8b65a1b5c5a5e57555f732ae3d0edd65a9702121ff3205"
CFG = Path("configs/three-neighbors.json")
PLAN = Path("reports/three-neighbors-plan.json")
OUT = Path("reports/three-neighbors.json")
RAW = d.archive(OUT)
N = 16
CODES = tuple("".join(x) for x in product("0123", "01", "0123"))
RATINGS = (2, 3, 4)
STEPS = old.STEPS
JOBS = tuple(product(RATINGS, (0,), STEPS))
SIZE = N * len(CODES) * len(JOBS)


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different neighbor protocol")
    cfg = json.loads(CFG.read_text())
    if (
        cfg["version"] != VERSION
        or cfg["backgrounds"] != N
        or cfg["new"] != SIZE
        or cfg["sites"] != [8, 9, 10]
        or cfg["interventions"] != N * len(CODES)
        or tuple("".join(x) for x in product(*cfg["options"])) != CODES
        or cfg["ratings"] != list(RATINGS)
        or cfg["loads_pN_nm"] != [old.LOADS[i] for i in RATINGS]
        or any(Path(k).is_symlink() or digest(Path(k)) != sha for k, sha in cfg["sources"].items())
    ):
        raise ValueError("Different earlier experiments or test cases")
    return cfg


def predict(code, rating):
    if (
        type(code) is not str
        or code not in CODES
        or type(rating) is not int
        or rating not in RATINGS
    ):
        raise ValueError("Invalid intervention or rating index")
    a, b, c = code
    return c in "23" or (c == "1" and b == "0" and (rating == 2 or (rating == 3 and a == "2")))


def variants(template):
    if (
        type(template) is not str
        or len(template) != 16
        or template[8:11] != "XYZ"
        or set(template[:8] + template[11:]) - set("0123")
    ):
        raise ValueError("Three unknown cuts at the wrong positions")
    return [template[:8] + k + template[11:] for k in CODES]


def register(pin, past, blocked):
    cfg = settings()
    used = set()
    forms = []
    rng = random.Random(cfg["seed"])
    reject = Counter()
    for _ in range(1000):
        sample = d.s.name(rng.getrandbits(32))
        q = sample[:8] + "XYZ" + sample[11:]
        names = variants(q)
        group = {current.e.cycle(w) for w in names}
        if any(w.count("0") >= 14 for w in names):
            reject["regular"] += 1
        elif any(d.s.number(w) in blocked for w in names):
            reject["balance"] += 1
        elif not group.isdisjoint(past):
            reject["history"] += 1
        elif len(group) != len(CODES) or not group.isdisjoint(used):
            reject["related"] += 1
        else:
            used.update(group)
            forms.append(q)
            if len(forms) == N:
                break
    if not d.fingerprint(pin) or len(forms) != N:
        raise ValueError("No complete set of eligible backgrounds")
    return dict(
        version=VERSION,
        protocol=PIN,
        source=digest(Path(__file__)),
        previous=pin,
        excluded=d.stamp(sorted(past)),
        blocked=d.stamp(sorted(blocked)),
        history=len(past),
        unbalanced=len(blocked),
        rejected=dict(reject),
        templates=forms,
        rotations=d.stamp(sorted(used)),
        words=[variants(q) for q in forms],
        answers={code: [predict(code, i) for i in RATINGS] for code in CODES},
        launches=SIZE,
    )


def names(plan):
    forms = plan["templates"]
    families = [variants(q) for q in forms]
    result = [w for g in families for w in g]
    keys = sorted({current.e.cycle(w) for w in result})
    if (
        len(forms) != N
        or plan["protocol"] != PIN
        or plan["version"] != VERSION
        or plan["source"] != digest(Path(__file__))
        or plan["words"] != families
        or len(keys) != N * len(CODES)
        or d.stamp(keys) != plan["rotations"]
        or any(w.count("0") >= 14 for w in result)
        or plan["launches"] != SIZE
        or d.encode(plan["answers"])
        != d.encode({k: [predict(k, i) for i in RATINGS] for k in CODES})
    ):
        raise ValueError("Different interventions or decisions")
    return result


def counts(bits):
    n = len(bits)
    tp = sum(v and target for target, v in bits)
    fp = sum(v and not target for target, v in bits)
    fn = sum(not v and target for target, v in bits)
    return dict(
        cases=n,
        matched=n - fn - fp,
        passed=tp + fp,
        predicted=tp + fn,
        false_pass=fn,
        false_fail=fp,
    )


def score(plan, table):
    wheels = names(plan)
    if set(table) != set(product(wheels, RATINGS, STEPS)) or any(
        type(v) is not bool for v in table.values()
    ):
        raise ValueError("Require every launch exactly once")
    wrong = []
    exact = []
    by_load = []
    for i in RATINGS:
        pairs = []
        unequal = 0
        for w in wheels:
            predicted = predict(w[8:11], i)
            a, b = (table[w, i, h] for h in STEPS)
            unequal += int(a != b)
            pairs.extend([(predicted, a), (predicted, b)])
        by_load.append(dict(rating=old.LOADS[i], **counts(pairs), disagree=unequal))
    by_panel = []
    for j, group in enumerate(plan["words"]):
        misses = []
        for w in group:
            for i, _, h in JOBS:
                want = predict(w[8:11], i)
                if table[w, i, h] != want:
                    misses.append(
                        dict(group=j, word=w, brake=old.LOADS[i], step=h, prediction=want)
                    )
        if not misses:
            exact.append(j)
        by_panel.append(len(misses))
        wrong.extend(misses)
    return dict(
        perfect=not wrong,
        exact=exact,
        by_load=by_load,
        errors=by_panel,
        counts=counts([(predict(w[8:11], i), y) for (w, i, _), y in table.items()]),
        missed=wrong,
    )
