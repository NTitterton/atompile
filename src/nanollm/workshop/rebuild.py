"""A draft and a single proposed replacement followed by independent deployment tests.

Keep simulation and sealing independent of the learned policies. Every panel
uses distinct physical builds per installation, including rejected proposals.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league

from . import cache, shims
from . import tooth_rows as rows
from . import two_drives as study

CONFIG = game.ROOT / "configs/rebuild.json"
PIN = "0b3961b4289fb8e8c6c3c180bf7fd66f1222dddf551afbeb645fe1e115e0b086"
ROOT = Path("runs/rebuild")
TRAIN = Path("reports/rebuild-train.json")
FIT = Path("reports/rebuild-fit.json")
OPENING = Path("reports/rebuild-opening.json")
CHOICES = Path("reports/rebuild-choices.json")
SCREEN = Path("reports/rebuild-screen.json")
FINAL = Path("reports/rebuild-final.json")
REPORT = Path("reports/rebuild.json")
GRADES = ("test", "refine", "endurance")
PANELS = ("train", "opening", "screen", *GRADES)
PREREQUISITES = {"opening": FIT, "screen": CHOICES, **dict.fromkeys(GRADES, FINAL)}
PUBLISHED = {"train": TRAIN, "opening": OPENING, "screen": SCREEN}
MOVES = ("start", *shims.CODES)
SOURCE_IDS = (*range(4), *range(132, 1536))
ORIGINAL = (4, 0, 3)


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed Rebuild study")
    d = json.loads(CONFIG.read_bytes())
    if (
        d["shims"] != shims.PIN
        or d["selection"] != shims.settings()["selection"]
        or tuple(d["panels"]) != PANELS
        or tuple(s["move"] for s in d["designs"]) != MOVES
        or d["panels"]["train"]["count"] != len(SOURCE_IDS)
    ):
        raise ValueError("Different settings or move order")
    return d


@lru_cache(maxsize=1)
def designs():
    locked = study.locked(settings()["selection"])
    result = []
    for item in settings()["designs"]:
        winner = locked[item["source"]][0].design
        if winner.h16 != 963 or item["mask"] not in (0, winner.s8):
            raise ValueError("Unexpected new cut")
        result.append(rows.Design(item["mask"], 963, winner.span, winner.axial, winner.clock))
    return tuple(result)


def menu(site):
    """The two controlled cuts hold spacing, axial position and register fixed."""
    dx, dz = shims.correction(site)
    out = tuple(
        rows.Design(*base.masks, round(base.span - dx, 6), round(base.axial - dz, 6), base.clock)
        if spec["correct"]
        else base
        for base, spec in zip(designs(), settings()["designs"], strict=True)
    )
    prior = shims.choices(site)
    if out[:3] != tuple(prior[i] for i in ORIGINAL) or len(set(out)) != 7 - int(out[1] == out[2]):
        raise ValueError("Changed assigned installation")
    return out


@lru_cache(maxsize=1)
def sites():
    old = shims.sites()
    cfg = settings()
    all_prior = study.earlier()
    all_prior.update(x for batch in study.installations().values() for x in batch)
    all_prior.update(x for batch in old.values() for x in batch)
    fresh = tuple(game.draw(**cfg["drawing"]))
    if len(set(fresh)) != len(fresh) or all_prior.intersection(fresh):
        raise ValueError("Repeated deployment site")
    result = {"train": tuple(old["train"][i] for i in SOURCE_IDS)}
    for key in PANELS[1:]:
        size = cfg["panels"][key]["count"]
        if not 1 <= size <= len(fresh):
            raise ValueError("Wrong panel size")
        result[key] = fresh[:size]
    return result


def mode(panel):
    if panel not in PANELS:
        raise ValueError("Unknown panel")
    spec = settings()["panels"][panel]
    return {k: spec[k] for k in ("dt", "pitches")}


def assigned(panel, site):
    candidates = menu(site)
    return tuple(candidates[i] for i in settings()["panels"][panel]["builds"])


def directory(panel, i):
    if panel not in PANELS or type(i) is not int or not 0 <= i < len(sites()[panel]):
        raise ValueError("Unexpected installation")
    return Path(panel) / f"site-{i:04d}.json.gz"


@lru_cache(maxsize=6)
def schedule(panel):
    spec = mode(panel)
    cohort = sites()[panel]
    ordered = [assigned(panel, x) for x in cohort]
    unique = sum(len(set(row)) for row in ordered)
    return dict(
        protocol=PIN,
        module=digest(Path(__file__)),
        shims=digest(Path(shims.__file__)),
        panel=panel,
        mode=spec,
        count=len(cohort),
        installations=fingerprint([x.vector for x in cohort]),
        menus=fingerprint([[m.vector for m in g] for g in ordered]),
        assignments=sum(map(len, ordered)),
        physical=unique,
        launches=unique * 8,
    )


def authorize(panel, seal):
    if panel == "train":
        if seal is not None:
            raise ValueError("No previous decision for the training panel")
        return None
    path = PREREQUISITES[panel]
    if not seal or not path.is_file() or digest(path) != seal:
        raise ValueError("Supply the published prerequisite digest")
    d = json.loads(path.read_bytes())
    required = [("training", TRAIN)]
    if panel != "opening":
        required.extend((("fit", FIT), ("opening", OPENING)))
    if panel in GRADES:
        required.extend((("choices", CHOICES), ("screen", SCREEN)))
    if (
        d["protocol"] != PIN
        or d["schedule"] != schedule("test")
        or any(d[k] != digest(p) for k, p in required)
    ):
        raise ValueError("Changed Rebuild inputs")
    return seal


def inspect(panel, site, records):
    """Check all physical inputs before associating a result with more than one move."""
    choices = assigned(panel, site)
    builds = dict.fromkeys(choices)
    if not isinstance(records, list) or len(records) != len(builds):
        raise ValueError("Wrong number of physical simulations")
    index = {}
    for machine, pair in zip(builds, records, strict=True):
        score, work = rows.verify(machine, site, mode(panel), pair)
        verdict = shims.bits(pair)
        if sum(verdict) + 8 * int(all(verdict)) != score * 16:
            raise ValueError("Different joint score")
        index[machine] = dict(passed=verdict, work=work)
    return [index[m] for m in choices]


def run(root, panel, *, pool=None, reserve=10, seal=None, stop=None, emit=None):
    plan = schedule(panel)
    seal = authorize(panel, seal)
    n = plan["count"] if stop is None else stop
    if type(n) is not int or n not in range(1, plan["count"] + 1):
        raise ValueError("Invalid installation limit")
    host = None if pool is None else study.identity()
    key = fingerprint(plan)
    folder = Path(root) / panel
    labels, files = [], []
    steps = count = 0
    with league.lock(folder, verify=pool is None):
        for i, x in enumerate(sites()[panel][:n]):
            p = Path(root) / directory(panel, i)
            request = dict(site=i, plan=key, seal=seal)
            if p.is_symlink():
                raise ValueError("Expected a regular measurement")
            fresh = not p.exists()
            if not fresh:
                data = league.restore(p)
                if host is None:
                    host = data["host"]
                    study.compatible(host)
                if (
                    set(data) != {"host", "request", "data"}
                    or data["host"] != host
                    or data["request"] != request
                ):
                    raise ValueError("Changed build, installation or score commitment")
            else:
                if pool is None:
                    raise ValueError("Missing Rebuild measurement")
                cache.budget(folder, reserve, 8_000_000)
                variants = list(dict.fromkeys(assigned(panel, x)))
                results = study.measure(pool, variants, x, plan["mode"])
                data = dict(host=host, request=request, data=results)
            records = data["data"]
            label = inspect(panel, x, records)
            labels.append(label)
            steps += sum(
                row["steps"] for pair in records for group in pair.values() for row in group
            )
            count += len(records) * 8
            if fresh:
                league.store(p, data)
                print(
                    panel,
                    "installation",
                    i + 1,
                    "of",
                    n,
                    "launches",
                    count,
                    "steps",
                    steps,
                    flush=True,
                )
            files.append(digest(p))
            if emit is not None:
                emit(panel, i, x, records, label)
        if n == plan["count"] and (
            count != plan["launches"] or len(list(folder.glob("site-*.json.gz"))) != n
        ):
            raise ValueError("Unexpected number of launch records")
    return dict(
        protocol=PIN,
        schedule=plan,
        seal=seal,
        host=host,
        count=n,
        receipts=fingerprint(files),
        launches=count,
        steps=steps,
        labels=fingerprint(labels),
    ), labels
