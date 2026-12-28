"""One adjustable S8–H16 mounting per measured installation, then eight launches."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league

from . import cache
from . import tooth_rows as rows
from . import two_drives as study

CONFIG = game.ROOT / "configs/shims.json"
PIN = "2f7f87a321a5e917a87ce7e88967a383e695eef37df66ba8ebefff3eebafeb15"
ROOT = Path("runs/shims")
TRAIN = Path("reports/shims-train.json")
SEAL = Path("reports/shims-choices.json")
REPORT = Path("reports/shims.json")
PANELS = ("train", *study.PANELS)
CODES = "ABCDEF"
STARTS = "01234567"


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed Shims study")
    doc = json.loads(CONFIG.read_bytes())
    model = json.loads((game.ROOT / "configs/models.json").read_bytes())["gpt-oss"]
    if (
        doc["study"] != study.PIN
        or tuple(doc["panels"]) != PANELS
        or doc["revision"] != model["revision"]
        or doc["backbone"] != model["model"]
        or doc["actions"] != list(CODES)
        or doc["starts"] != list(STARTS)
        or doc["roles"] != ["opening", "model", "known"]
    ):
        raise ValueError("Unexpected machines, model or draw order")
    return doc


@lru_cache(maxsize=1)
def originals():
    doc = settings()
    shortlist = study.locked(doc["selection"])
    choices = tuple(shortlist[k][0].design for k in doc["roles"])
    if any(b.masks != (0, 963) for b in choices) or len(set(choices)) != 3:
        raise ValueError("Expected three different mountings with the same teeth")
    return choices


def correction(site):
    case = site.trials()[0]

    def nearest(key):
        step = settings()["shim"][key]
        return round(case[key + "_delta"] / step) * step

    return nearest("span"), nearest("axial")


def choices(site):
    """A–C stay fixed. D–F counteract each measured error on a discrete grid."""
    bases = originals()
    dx, dz = correction(site)
    return bases + tuple(
        rows.Design(*b.masks, round(b.span - dx, 6), round(b.axial - dz, 6), b.clock) for b in bases
    )


@lru_cache(maxsize=1)
def sites():
    cfg = settings()["panels"]
    draws = {k: tuple(game.draw(cfg[k]["seed"], count=cfg[k]["count"])) for k in PANELS[:2]}
    fresh = draws["train"] + draws["test"]
    previous = study.earlier()
    previous.update(s for panel in study.installations().values() for s in panel)
    if len(set(fresh)) != len(fresh) or previous.intersection(fresh):
        raise ValueError("Repeated installation")
    for k in PANELS[2:]:
        draws[k] = draws["test"][: cfg[k]["count"]]
    return draws


def mode(panel):
    if panel not in PANELS:
        raise ValueError("Unknown Shims panel")
    return {k: settings()["panels"][panel][k] for k in ("pitches", "dt")}


@lru_cache(maxsize=4)
def schedule(panel):
    inputs = sites()[panel]
    designs = [choices(s) for s in inputs]
    physical = sum(len(set(g)) for g in designs)
    return dict(
        protocol=PIN,
        selection=settings()["selection"],
        module=digest(Path(__file__)),
        panel=panel,
        mode=mode(panel),
        count=len(inputs),
        installations=fingerprint([s.vector for s in inputs]),
        menus=fingerprint([[b.vector for b in g] for g in designs]),
        unique_designs=len(set().union(*designs)),
        assignments=6 * len(inputs),
        integrations=physical,
        launches=physical * 8,
    )


def bits(pair):
    return [int(r["admissible"]) for key in rows.DRIVES for r in pair[key]]


def read_site(site, spec, records):
    """Verify each distinct simulation before expanding duplicate actions."""
    menu = choices(site)
    physical = dict.fromkeys(menu)
    if len(records) != len(physical):
        raise ValueError("Missing or extra distinct Shims machine")
    result = {}
    for b, pair in zip(physical, records, strict=True):
        score, work = rows.verify(b, site, spec, pair)
        verdicts = bits(pair)
        if len(verdicts) != 8 or score * 16 != sum(verdicts) + 8 * int(all(verdicts)):
            raise ValueError("Wrong joint score")
        result[b] = dict(passed=verdicts, work=work)
    return [result[b] for b in menu]


def locked(sha256):
    if not sha256 or not SEAL.is_file() or digest(SEAL) != sha256:
        raise ValueError("Supply the published Shims deployment digest")
    doc = json.loads(SEAL.read_bytes())
    if (
        doc["protocol"] != PIN
        or doc["schedule"] != schedule("test")
        or doc["training"] != digest(TRAIN)
    ):
        raise ValueError("Changed installation, choice or training commitment")
    return sha256


def run(root, panel, *, pool=None, reserve=10, sha256=None, stop=None, emit=None):
    """One compressed receipt per installation. Consume choices only to verify the seal."""
    if (panel == "train") != (sha256 is None):
        raise ValueError("Require a deployment commitment for test and both repeats only")
    seal = None if panel == "train" else locked(sha256)
    plan = schedule(panel)
    n = plan["count"] if stop is None else stop
    if type(n) is not int or not 1 <= n <= plan["count"]:
        raise ValueError("Invalid installation count")
    spec = plan["mode"]
    stamp = fingerprint(plan)
    folder = Path(root) / panel
    host = study.identity() if pool is not None else None
    steps = launches = 0
    hashes = []
    labels = []
    with league.lock(folder, verify=pool is None):
        for i, site in enumerate(sites()[panel][:n]):
            path = folder / f"site-{i:04d}.json.gz"
            req = dict(plan=stamp, seal=seal, site=i)
            new = not path.exists()
            if new:
                if pool is None:
                    raise ValueError("Missing Shims measurement")
                cache.budget(folder, reserve, 8_000_000)
                builds = list(dict.fromkeys(choices(site)))
                data = study.measure(pool, builds, site, spec)
                record = dict(host=host, request=req, data=data)
            else:
                record = league.restore(path)
                if host is None:
                    host = record["host"]
                    study.compatible(host)
                if record["host"] != host or record["request"] != req:
                    raise ValueError("Unexpected request or host for Shims")
            if set(record) != {"host", "request", "data"}:
                raise ValueError("Unexpected Shims fields")
            records = record["data"]
            labels.append(read_site(site, spec, records))
            steps += sum(r["steps"] for pair in records for group in pair.values() for r in group)
            launches += 8 * len(records)
            if new:
                league.store(path, record)
                print(
                    panel,
                    "installation",
                    i + 1,
                    "of",
                    n,
                    "launches",
                    launches,
                    "steps",
                    steps,
                    flush=True,
                )
            if emit is not None:
                emit(panel, i, site, records)
            hashes.append(digest(path))
        if n == plan["count"] and (
            launches != plan["launches"] or len(list(folder.glob("site-*.json.gz"))) != n
        ):
            raise ValueError("Unexpected Shims launch or receipt count")
    receipt = dict(
        protocol=PIN,
        panel=panel,
        schedule=plan,
        choices=seal,
        host=host,
        receipts=fingerprint(hashes),
        labels=fingerprint(labels),
        steps=steps,
        count=n,
        launches=launches,
    )
    return receipt, labels
