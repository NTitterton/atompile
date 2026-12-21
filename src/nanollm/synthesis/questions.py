"""Measured reference observations and target-free input text for a five-field adapter."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.curriculum import examples, write
from atompile.fetch import atomic_json, digest
from atompile.tasks import Example, seed
from nanollm.gears.tournament import fingerprint

from . import teachers
from .space import CENTER, Request, program_codes, requests

ROLES = ("supervision", "play", "validation", "test")


def summarize(r):
    if r["status"] == "unseated":
        return "unseated"
    delivery = r["delivery_fraction"]
    work = "unknown" if delivery is None else f"{delivery:.3f}"
    return (
        f"{r['status']} after {r['elapsed_ps']:.2f} ps, ratio {r['ratio_fraction']:.3f}, "
        f"phase {r['peak_phase_teeth']:.3f} teeth, peak reaction {r['peak_reaction_nn']:.2f} nN, "
        f"min gap/sigma {r['min_r_over_sigma']:.3f}, delivered fraction {work}"
    )


def prompt(request, reading):
    w = request.window
    driver, follower = w.pair.split("-")
    clock = int(follower[1:]) - 1
    return (
        f"Design a diamondoid gear pair. Driver {driver}, follower {follower}. "
        f"Center distance {w.span:.2f} Å, axial offset {w.axial:+.2f} Å. "
        f"Drive at {w.pitch} ps per tooth against {w.load:+d} pN nm. "
        f"Support limit {request.support} nN. Prioritize {request.goal} under placement and load errors.\n"
        f"Uncut center measurement over two pitches: {summarize(reading)}.\n"
        "Choose one code in each field. 0xx and 1xx select driver and follower surface edits. "
        "00 keeps the teeth intact. 200 to 208 add -1 to +1 Å in 0.25 Å spacing steps. "
        "300 to 306 add -3 to +3 Å to the axial offset. "
        f"400 to 4{clock:02d} select the starting follower tooth."
    )


def alphabet(choices):
    return tuple(f"{i}{j:02d}" for i, menu in enumerate(choices) for j in menu)


@dataclass(frozen=True)
class Observation:
    role: str
    request: Request
    reference: dict
    program: tuple | None = None
    teacher_utility: float | None = None

    def __post_init__(self):
        is_sft = self.role == "supervision"
        if (
            self.role not in ROLES
            or (self.program is not None) != is_sft
            or (self.teacher_utility is not None) != is_sft
            or is_sft
            and not -1 <= self.teacher_utility <= 1.000001
        ):
            raise ValueError("Only supervision may have a target")
        r = self.reference
        w = self.request.window
        if r["status"] != "unseated" and (
            r["clock"] != 0
            or r["load_pn_nm"] != w.load
            or r["pitch_ps"] != w.pitch
            or not np.isclose(r["span_angstrom"], w.span)
            or not np.isclose(r["axial_angstrom"], w.axial)
            or r["requested_pitches"] != 2
            or r["cold_start"]
            or r["sigma_multiplier"] != 1
        ):
            raise ValueError("Wrong reference observation")

    def record(self):
        return dict(
            role=self.role,
            request=self.request.record(),
            reference=self.reference,
            program=None if self.program is None else list(self.program),
            teacher_utility=self.teacher_utility,
        )

    def cache_input(self, domain):
        """Internal cache format. A reference code here is never an optimization label."""
        w = self.request.window
        choices = domain.choices(w.pair)
        if self.program is not None:
            domain.build(w, self.program)
        split = "train" if self.role in ("supervision", "play") else self.role
        return Example(
            split,
            "assembly/" + w.pair,
            "assembly_context",
            "moore",
            w.pair,
            (),
            prompt(self.request, self.reference),
            alphabet(choices),
            program_codes(CENTER)[0],
            json.dumps(self.record(), sort_keys=True, separators=(",", ":"), allow_nan=False),
        )

    @classmethod
    def read(cls, ex, domain):
        data = json.loads(ex.details)
        target = data["program"]
        obj = cls(
            data["role"],
            Request.read(data["request"]),
            data["reference"],
            None if target is None else tuple(target),
            data["teacher_utility"],
        )
        if obj.cache_input(domain) != ex:
            raise ValueError("Unverified cache input")
        return obj


def teacher_rows(cfg, domain, folder):
    for window, programs, metrics in teachers.read_competitions(cfg, domain, folder):
        for spec, move, best, reference in teachers.winners(cfg, window, programs, metrics):
            yield Observation("supervision", spec, reference, move, best["utility"])


def split_requests(cfg, role):
    pairs = list(cfg["training_pairs"])
    if role == "test":
        pairs.extend(cfg["transfer_pairs"])
    return [request for pair in pairs for request in requests(cfg, role, pair)]


def references(cfg, domain, role, dest, jobs, recipe):
    items = split_requests(cfg, role)

    def measure(idx):
        spec = items[idx]
        key = fingerprint(dict(request=spec.record(), recipe=recipe))
        path = dest / role / f"{idx:05d}.json"
        if path.exists():
            row = teachers.load(path)
            if row["key"] != key or fingerprint(row["metrics"]) != row["sha256"]:
                raise ValueError("Changed center measurement")
            y = row["metrics"]
        else:
            y = domain.measure((spec, CENTER, {}, 2, 0.02))
            atomic_json(path, dict(key=key, metrics=y, sha256=fingerprint(y)))
        return Observation(role, spec, y)

    with ThreadPoolExecutor(jobs) as workers:
        for idx, record in enumerate(workers.map(measure, range(len(items)))):
            if idx % 100 == 0:
                print(role, idx + 1, "of", len(items), flush=True)
            yield record


def freeze(cfg, domain, dest, source, role, *, jobs=3, lock=None):
    if role not in ROLES or not 1 <= jobs <= 12:
        raise ValueError("Unknown partition or unsafe job count")
    if role == "test" and lock is None:
        raise ValueError("Lock the assembly policy first")
    label = dest / (role + ".json")
    path = label.with_suffix(".parquet")
    metadata = dict(
        settings=fingerprint(cfg),
        role=role,
        preparation=digest(Path(__file__)),
        lock=digest(lock) if role == "test" else None,
        receipt=teachers.provenance(cfg),
    )
    if role == "supervision":
        metadata["teachers"] = {
            k: digest(source / k / "manifest.json") for k in cfg["training_pairs"]
        }
        records = teacher_rows(cfg, domain, source)
    else:
        records = references(cfg, domain, role, dest / "reference", jobs, fingerprint(metadata))
    inputs = [r.cache_input(domain) for r in records]
    inputs.sort(key=lambda e: seed("assembly/" + e.id))
    if not inputs or len({e.id for e in inputs}) != len(inputs):
        raise ValueError("Empty or repeated request")
    if label.is_file():
        if list(examples([path])) != inputs:
            raise ValueError("Changed request data")
    else:
        write(inputs, path)
    teachers.persist(label, dict(**metadata, count=len(inputs), sha256=digest(path)))
    print(role, len(inputs), digest(path), flush=True)


def read(cfg, domain, dest, role, *, lock=None):
    if role not in ROLES or (role == "test" and lock is None):
        raise ValueError("Invalid or unlocked request")
    meta = teachers.load(dest / (role + ".json"))
    src = dest / (role + ".parquet")
    if (
        meta["sha256"] != digest(src)
        or meta["role"] != role
        or meta["settings"] != fingerprint(cfg)
        or meta["preparation"] != digest(Path(__file__))
        or meta["lock"] != (digest(lock) if role == "test" else None)
    ):
        raise ValueError("Configuration, code or prompt changed")
    rows = [Observation.read(e, domain) for e in examples([src])]
    if len(rows) != meta["count"] or any(r.role != role for r in rows):
        raise ValueError("Unexpected set of cases")
    if role == "supervision":
        expected = {
            Request(w, support, goal)
            for pair in cfg["training_pairs"]
            for w in teachers.windows(cfg, role, pair)
            for support in cfg["supervision"]["support"]
            for goal in cfg["supervision"]["goals"]
        }
    else:
        expected = set(split_requests(cfg, role))
    if len(rows) != len(expected) or {r.request for r in rows} != expected:
        raise ValueError("Incorrect request split")
    return rows
