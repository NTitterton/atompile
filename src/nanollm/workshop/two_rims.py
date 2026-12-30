"""Move every previously passing gear body to the lightest minimum-diameter rim."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from atompile import two_rims as score
from atompile.fetch import digest

from . import balanced_rim as bal
from . import force_choices as fields
from .body_archive import compressed

d = fields.d
c = d.c

SPEC = Path("configs/two-rims.json")
PIN = "12dd944e94e48b8bdde2b686e1b3c98205ab43cd5d35a001ba9941b2c517fcd1"
PLAN = Path("reports/two-rims-plan.json")
RAW = Path("reports/two-rims.json.gz")
AUDIT = Path("reports/two-rims-audit.json")
RESULT = Path("reports/two-rims.json")


def rules():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Different two-rim plan")
    spec = d.read(SPEC)
    fields.settings()
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in spec["source"].items())
        or spec["driver"] != 0
        or tuple(spec["masks"]) != score.MASKS
        or tuple(spec["conditions"]) != score.FIELDS
    ):
        raise ValueError("Changed controls or protocol")
    return spec


def choices():
    _, body = c.stock()
    # Recover all passing 963 drawings directly from the original selections.
    screen = d.read(Path("reports/body-screen.json"))["selected"]
    ids = {
        "ring": d.deletion_ids()["ring"],
        "spring-varied": body.project([c.Slot(*slot) for slot in screen["slots"]]),
    }
    search = d.read(Path("reports/body-topology.json"))["searches"]["updated"]
    for seed, row in search.items():
        ids["updated-" + seed] = np.array(row["choice"]["removed_carbon_ids"])
    previous = d.read(d.LIGHTER)["selection"]
    response = d.read(d.RELAXED)
    for name, rec in response["drawings"].items():
        if response["judgments"][name]["status"] != "passed":
            continue
        seed, arm, floor = rec["entries"][0]
        where = np.array(previous[str(seed)][arm]["choices"][str(floor)]["removed_carbon_ids"])
        if c.stamp(where) != rec["carbon_sha256"]:
            raise ValueError("Changed selection")
        ids[name] = where
    return ids


def controls(cfg, ids):
    known = {}
    previous = {}
    for source in (d.EARLIER, d.RELAXED):
        doc = d.read(source)
        for k, grade in doc["judgments"].items():
            if grade["status"] != "passed":
                continue
            key = "963." + k
            trial = dict(readings=doc["readings"][k], failure=None)
            info = score.q.describe(cfg, trial)
            if k in previous or info["grade"] != grade:
                raise ValueError("Changed earlier decision")
            known["original", key] = trial
            previous[k] = info
    if set(previous) != set(ids) or len(ids) != 12:
        raise ValueError("Different passing set")
    small = compressed(d.TRACES, 12_000_000)
    source = compressed(fields.RAW, 12_000_000)
    results = d.read(fields.RESULT)
    mapping = {
        "963.ring": "ring",
        "963.240317-refresh-296": "lighter",
        "975.240317-refresh-296": "small",
    }
    for name in ("ring", "240317-refresh-296"):
        key = "975." + name
        known["original", key] = small[key]
    for key, label in mapping.items():
        trial = source["morse"][label]
        if known["original", key] != source["original"][label] or results["drawings"]["morse"][
            label
        ] != score.q.describe(cfg, trial):
            raise ValueError("Different force comparison")
        known["morse", key] = trial
    if len(known) != 17:
        raise ValueError("Missing controls")
    return known, previous, results


def transfer(body, source, original, ids, uncut, driver):
    atom_ids = d.to_original(original, ids)
    indices = d.in_part(source, atom_ids)
    v = body.build(indices)
    rotor = v.part
    if (
        not np.array_equal(body.xyz[indices], original.part.atoms.xyz[ids])
        or d.outside(rotor, 32) != d.outside(body.base, 32)
        or rotor.radius != body.base.radius
    ):
        raise ValueError("Different cut or exposed rim")
    xy = bal.center(rotor)
    combined = bal.distance(uncut, xy)
    shaft = float(np.linalg.norm(xy))
    return rotor, dict(
        carbon_sha256=c.stamp(ids),
        intact_sha256=c.stamp(atom_ids),
        removed=len(ids),
        sites=len(rotor.atoms),
        follower=d.f.signature(rotor),
        diameter_A=2 * rotor.radius,
        mass_mDa=c.mass(driver.atoms) + c.mass(rotor.atoms),
        interior_A=v.checks["center_change_angstrom"],
        combined_A=combined,
        shaft_A=shaft,
        balanced=combined <= c.MAX_DRIFT and shaft <= c.MAX_DRIFT,
    )


def layouts(spec, ids):
    driver, _ = c.stock()
    original = d.rows.variant("H16", 963)
    uncut = bal.center(d.rows.material("H16")[0])
    old = d.f.fleet()
    light = d.read(d.RELAXED)["drawings"]
    small = d.read(d.CYCLES)["drawings"]
    parts, drawings, stops = {}, {}, {}
    for mask in score.MASKS:
        source = d.rows.variant("H16", mask)
        body = c.Body(source.part)
        d.verify_common(original, source, body)
        for name, where in ids.items():
            key = f"{mask}.{name}"
            try:
                rotor, info = transfer(body, source, original, where, uncut, driver)
            except c.Rejected as exc:
                stops[key] = str(exc)
                continue
            if mask == 963:
                if name in light:
                    prior = light[name]
                    if (
                        prior["pair_mDa"] != info["mass_mDa"]
                        or prior["carbon_sha256"] != info["carbon_sha256"]
                    ):
                        raise ValueError("Changed light cut")
                elif d.f.signature(old[name].machine.follower) != info["follower"]:
                    raise ValueError("Changed compliance cut")
            else:
                other = drawings["963." + name]
                if (
                    other["mass_mDa"] - info["mass_mDa"] != 1249824
                    or info["intact_sha256"] != other["intact_sha256"]
                    or key in small
                    and small[key]["follower"] != info["follower"]
                ):
                    raise ValueError("Different material or outside diameter")
            parts[key] = rotor
            drawings[key] = dict(mask=mask, body=name, **info)
    if (
        stops != spec["geometry_stops"]
        or len(parts) != 23
        or len({r["follower"] for r in drawings.values()}) != len(parts)
    ):
        raise ValueError("Unexpected geometry results")
    return driver, drawings, stops, parts


def plan(cfg):
    spec = rules()
    ids = choices()
    driver, drawings, stops, parts = layouts(spec, ids)
    known, previous, results = controls(cfg, ids)
    predicted = score.forecast(cfg, spec, drawings, previous, results)
    cases = [[field, k] for field in score.FIELDS for k in drawings]
    header = dict(
        version="two-rims-plan-1",
        rules=PIN,
        code=digest(Path(__file__)),
        score=digest(Path(score.__file__)),
        driver=d.f.signature(driver),
        drawings=drawings,
        stops=stops,
        cuts={k: v.tolist() for k, v in ids.items()},
        controls={
            k + "." + n: hashlib.sha256(c.encode(v)).hexdigest() for (k, n), v in known.items()
        },
        forecast=predicted,
        order=cases,
    )
    return spec, header, parts, known
