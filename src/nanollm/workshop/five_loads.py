"""Run a precommitted set of rigid load trials on twelve public H16 bodies."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from atompile import brake
from atompile.fetch import digest
from nanollm.gears import dynamics, parts, tandem
from nanollm.rival import game
from nanollm.transmission import torque

from . import body_cuts as c
from . import body_topology as t
from . import tooth_rows as rows

CONFIG = Path("configs/five-loads.json")
PIN = "86b167865f25ca2d06ca787eac56a0ff659bea396195b2cd57f7ce97497a4ed4"
DRAWINGS = Path("reports/five-loads-plan.json")
ROOT = Path("runs/five-loads")
REUSED = Path("reports/body-drives.json")
LIMIT = 250000
REPLAY = (("speed", 0, "moving_forward"), ("torque", 7, "cold_reverse"))


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed load plan")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        cfg["conditions"] != list(rows.STARTS)
        or cfg["drivers"] != list(rows.DRIVES)
        or cfg["support_nN"] != game.settings()["duty"]["support"]
    ):
        raise ValueError("Different drive configuration")
    return cfg


@dataclass(frozen=True)
class Rig:
    name: str
    machine: parts.Mesh

    @property
    def vector(self):
        p = settings()
        return ["S8", self.name, p["span_A"], p["axial_A"], p["register"]]

    def assembly(self):
        return self.machine, tandem.Mount(*self.vector[2:])


def signature(part):
    x = hashlib.sha256()
    for a, dtype in [(part.atoms.numbers, "<i2"), (part.atoms.xyz, "<f8"), (part.bonds, "<i8")]:
        x.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return x.hexdigest()


def describe(rig):
    """Widths bound all center positions throughout a rotation about the fixed axes."""
    mesh, mount = rig.assembly()
    a, b = mesh.driver, mesh.follower
    combined = np.r_[a.atoms.xyz[:, 2], b.atoms.xyz[:, 2] + mount.axial]
    width = max(a.radius, mount.span + b.radius) - min(-a.radius, mount.span - b.radius)
    return dict(
        name=rig.name,
        driver=signature(a),
        follower=signature(b),
        driver_atoms=len(a.atoms),
        follower_atoms=len(b.atoms),
        mass_mDa=c.mass(a.atoms) + c.mass(b.atoms),
        moment_Da_A2=b.inertia,
        envelope_A=[width, 2 * max(a.radius, b.radius), float(np.ptp(combined))],
        diameters_A=[2 * a.radius, 2 * b.radius],
    )


@lru_cache(maxsize=1)
def fleet():
    cfg = settings()
    docs = {}
    for key, pin in cfg["shapes"].items():
        p = Path("reports") / key
        if digest(p) != pin:
            raise ValueError("Changed geometry selections")
        docs[key] = json.loads(p.read_bytes())
    a, b = c.stock()
    intact = rows.variant("H16", 0).part
    if signature(a) != signature(rows.material("S8")[0]) or signature(intact) != signature(
        rows.material("H16")[0]
    ):
        raise ValueError("Changed intact reference")
    if cfg["span_A"] - a.radius - 32 <= 3 * 3.4:
        raise ValueError("A body edit can contact the other rotor")
    gears = {"intact": intact, "reference": b.base}
    for name, k in (
        ("ring", "ring"),
        ("selected", "selected"),
        ("spring-ring", "ring"),
        ("spring-varied", "selected"),
    ):
        doc = docs["body-screen.json" if name.startswith("spring-") else "body-search.json"]
        gears[name] = c.recover(doc, k)[1]
    for arm in t.ARMS:
        for seed in t.SEEDS:
            gears[f"{arm}-{seed}"] = t.recover(docs["body-topology.json"], arm, seed)[1]
    if list(gears) != cfg["bodies"] or len({signature(q) for q in gears.values()}) != 12:
        raise ValueError("Different lineup")
    return {key: Rig(key, parts.Mesh(a, part)) for key, part in gears.items()}


def cases(load_index, tooth):
    p = settings()
    if (
        type(load_index) is not int
        or not 0 <= load_index < len(p["loads_pN_nm"])
        or type(tooth) is not int
        or tooth not in p["tooth_indices"]
    ):
        raise ValueError("Invalid load or start")
    site = game.Installation(tooth, 0.0, 0.0, 0.0, 0.0, 0.0)
    trials = site.trials()
    for drive in rows.DRIVES:
        for name, case in zip(rows.STARTS, trials, strict=True):
            if (
                case["scale"] != 1
                or case["pitch_ps"] != p["pitch_ps"]
                or case["span_delta"]
                or case["axial_delta"]
                or case["start"] != tooth
                or case["cold"] != name.startswith("cold")
                or abs(case["load_pn_nm"]) != p["previous_load_pN_nm"]
                or (case["load_pn_nm"] < 0) != name.endswith("reverse")
            ):
                raise ValueError("Changed nominal conditions")
            value = math.copysign(p["loads_pN_nm"][load_index], case["load_pn_nm"])
            yield drive, name, dict(case, load_pn_nm=value)


def mode(panel):
    return dict(pitches=settings()["pitches"], dt=settings()["panels"][panel])


def prior(key):
    _, name, i, _ = key
    p = settings()
    return name in p["previous"] and p["loads_pN_nm"][i] == p["previous_load_pN_nm"]


def jobs(panel, all_jobs=False):
    p = settings()
    if panel not in p["panels"]:
        raise ValueError("Unknown panel")
    for i in range(len(p["loads_pN_nm"])):
        for tooth in p["tooth_indices"]:
            for name in p["bodies"]:
                key = (panel, name, i, tooth)
                if all_jobs or not prior(key):
                    yield key


def filename(key):
    panel, label, i, j = key
    if (
        label not in settings()["bodies"]
        or panel not in settings()["panels"]
        or type(i) is not int
        or not 0 <= i < len(settings()["loads_pN_nm"])
        or type(j) is not int
        or j not in settings()["tooth_indices"]
    ):
        raise ValueError("Invalid trial group")
    return f"{panel}/{label}.{i}.{j}.json.gz"


def plan():
    p = settings()
    docs = {k: describe(m) for k, m in fleet().items()}
    ref = docs["reference"]
    for d in docs.values():
        d["within_envelope"] = all(
            x <= y + 1.0e-9
            for x, y in zip(
                d["envelope_A"] + d["diameters_A"],
                ref["envelope_A"] + ref["diameters_A"],
                strict=True,
            )
        )
        d["budgets"] = [
            n
            for n in p["mass_percent"]
            if d["within_envelope"] and 100 * d["mass_mDa"] <= n * ref["mass_mDa"]
        ]
    n = sum(len(list(jobs(a, True))) for a in p["panels"])
    actual = sum(len(list(jobs(a))) for a in p["panels"])
    sources = {
        q: digest(Path(q))
        for q in (
            str(CONFIG),
            *(str(Path("reports") / k) for k in p["shapes"]),
            "scripts/workshop/body_drives.py",
        )
    }
    return dict(
        version="five-loads-plan-v1",
        plans=sources,
        drawings=docs,
        launches=8 * n,
        new=actual * 8,
        reused=(n - actual) * 8,
        replays=len(REPLAY) * n // 8,
        modules={
            m.__name__: digest(Path(m.__file__))
            for m in (rows, c, t, dynamics, parts, tandem, torque, game, brake)
        },
        runner=digest(Path(__file__)),
    )


def seal(expected):
    if digest(DRAWINGS) != expected or plan() != json.loads(DRAWINGS.read_bytes()):
        raise ValueError("Different plan")
    return dict(
        plan=expected,
        kernels={
            k: digest(f)
            for k, f in {
                "contacts": parts.LIBRARY,
                "speed": Path(dynamics.__file__).with_name("_trajectory.so"),
                "torque": torque.LIBRARY,
            }.items()
        },
    )


def group(key, saved=None):
    panel, name, i, tooth = key
    model = fleet()[name]
    spec = mode(panel)
    records = []
    if saved is not None and len(saved) != 8:
        raise ValueError("Expected eight starts")
    for drive, label, case in cases(i, tooth):
        if saved is None:
            result = rows.launch(model, case, spec, drive)
        else:
            result = saved[len(records)]["result"]
        rows.check(model, case, spec, drive, result)
        records.append(dict(drive=drive, start=label, result=result))
    if saved is not None and c.encode(records) != c.encode(saved):
        raise ValueError("Changed assignment")
    return records


def check_file(path, key, identity):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    with gzip.open(path, "rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized receipt")
    doc = json.loads(raw)
    if c.encode(dict(**identity, key=key, records=doc["records"])) != raw:
        raise ValueError("Different receipt")
    return group(key, doc["records"])


def budget(root, reserve, allowance):
    if (
        not math.isfinite(reserve)
        or reserve < 1
        or shutil.disk_usage(root).free < reserve * 1.0e9 + allowance
    ):
        raise ValueError("Insufficient reserve")


def visit(root, key, identity, reserve, verify):
    path = root / filename(key)
    if prior(key):
        raise ValueError("Reuse the first panel")
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected link")
    if path.exists() or verify:
        records = check_file(path, key, identity)
    else:
        budget(root, reserve, 5000000)
        records = group(key)
        raw = c.encode(dict(**identity, key=key, records=records))
        if len(raw) > LIMIT:
            raise ValueError("Oversized record")
        payload = gzip.compress(raw, compresslevel=6, mtime=0)
        with NamedTemporaryFile(dir=path.parent) as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
        check_file(path, key, identity)
    return sum(r["result"]["steps"] for r in records)
