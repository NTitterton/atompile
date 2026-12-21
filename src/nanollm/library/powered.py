"""Paired measurement of 16 legal programs with constant torque and a passive guide.

The records here are raw trajectories reduced to diagnostics by the existing
two-shaft integrator. Goals and support ratings never alter the motion.
"""

from __future__ import annotations

import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from atompile.fetch import GB, atomic_json, digest
from nanollm.gears import duty
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import space, teachers
from nanollm.transmission import coupled

from . import physical

PLAN = Path("configs/motor-policy.json")
ROOT = Path("runs/motor-policy")
MODEL = Path("artifacts/alternatives/nanollm-motor")
REPORT = Path("reports/motor-policy.json")
TRAIN = ("supervision", "play", "validation")
TEST = ("test", "refine")
SIZES = dict(supervision=1152, play=768, validation=72, test=128, refine=32)
read = physical.read


def reference():
    """Use only the frozen programs nominated on the supervised partition."""
    cfg, prior = read(physical.PLAN), read(physical.PREVIOUS)
    screen = physical.ROOT / "screen"
    info = read(screen / "frozen.json")
    menus = read(screen / "recipe.json")
    archive = info["archive"]
    if (
        info["role"] != "screen"
        or info["source"] != digest(screen / "recipe.json")
        or menus["cfg"] != cfg
        or menus["prior"] != prior
        or menus["choices"] != physical.nominations(cfg, prior)
        or set(archive) != set(prior["training_pairs"] + prior["transfer_pairs"])
        or archive["S16-S8"] != physical.reverse(archive["S8-S16"])
    ):
        raise ValueError("Unrecognized candidate archive")
    for pair in prior["training_pairs"]:
        chosen = info["selection"][pair]["indices"]
        if (
            len(chosen) != cfg["size"]
            or len(set(chosen)) != len(chosen)
            or [menus["choices"][pair][i] for i in chosen] != archive[pair]
        ):
            raise ValueError("Changed training nominations")
    return archive


def windows(role, protocol, cfg, prior):
    if role in TRAIN:
        indexed = list(enumerate(physical.requests(cfg, prior, role)))
    elif role in TEST:
        indexed = list(enumerate(physical.operating_tests(cfg, prior)))
        if role == "refine":
            subset = protocol["refine"]
            indexed = [(i, r) for i, r in indexed if i % subset["stride"] == subset["slot"]]
    else:
        raise ValueError("Unknown constant-torque partition")
    if len(indexed) != SIZES[role] or len({q.window for _, q in indexed}) != len(indexed):
        raise ValueError("Missing or repeated operating windows")
    return indexed


def assignments(role, protocol, cfg, req, index):
    """Use the exact four parent challenges at test even for half-step repeats."""
    if role in TEST:
        key = "test"
        cases = space.stresses(cfg, req, key, index)
    else:
        key = role
        template = {"seed": f"{protocol['seed']}/{role}", "play": {"stresses": 3}}
        cases = space.stresses(template, req, "play", index)
    opts = protocol[key]
    pitches = opts["pitches"]
    if pitches == "cycle":
        pitches = math.lcm(*(int(s[1:]) for s in req.window.pair.split("-")))
    return dict(
        dt=protocol[role]["dt"],
        pitches=pitches,
        conditions=[cases[i] for i in opts["cases"]],
    )


def motor(req, case, dt):
    return duty.Duty(
        loads=(case.get("load_pn_nm", req.load),),
        pitch_ps=case.get("pitch_ps", req.pitch),
        support_nn=req.support,
        dt_ps=dt,
        start=case.get("start", 0),
        axial_delta=case.get("axial_delta", 0),
        span_delta=case.get("span_delta", 0),
        scale=case.get("scale", 1.0),
    )


def measure(pair, mount, request, case, job, plan):
    return coupled.run(
        pair,
        mount,
        motor(request, case, job["dt"]),
        cold=case.get("cold", False),
        pitches=job["pitches"],
        stiffness=plan["stiffness_n_m"],
        zeta=plan["damping_ratio"],
    )[0]


def certificates(root, role):
    if role in TRAIN:
        return None
    forecast = root / "predictions.json"
    result = read(forecast)
    if (
        result["choice"] != read(root / "locked.json")
        or result["parent"] != digest(physical.ROOT / "test/forecast.json")
        or result["plan"] != digest(PLAN)
        or len(result["decisions"]) != 128
        or result["sha256"] != fingerprint(result["decisions"])
    ):
        raise ValueError("Lock powered and original predictions before integration")
    return digest(forecast)


def protocol(root, role, archive):
    plan = read(PLAN)
    native = Path(coupled.__file__).parent
    files = [
        Path(__file__),
        Path(physical.__file__),
        Path(duty.__file__),
        *(
            native / f
            for f in ("coupled.py", "coupled.c", "chain.c", "radial.py", "torque.py", "_coupled.so")
        ),
    ]
    return dict(
        role=role,
        plan=plan,
        cfg=read(physical.PLAN),
        prior=read(physical.PREVIOUS),
        library=archive,
        source=digest(physical.ROOT / "screen/frozen.json"),
        mechanics=teachers.provenance(plan),
        code={p.name: digest(p) for p in files},
        forecasts=certificates(root, role),
    )


def specification(settings, identity, i, req):
    programs = physical.programs(req.window, settings["library"])
    if len(programs) != 16:
        raise ValueError("Expected all 16 library actions")
    return dict(
        identity=identity,
        index=i,
        request=req.record(),
        programs=programs,
        **assignments(settings["role"], settings["plan"], settings["cfg"], req, i),
    )


def verify_result(block, spec):
    if (
        {k: v for k, v in block.items() if k != "trials"} != spec
        or len(block["trials"]) != len(spec["programs"])
        or any(len(g) != len(spec["conditions"]) for g in block["trials"])
    ):
        raise ValueError("Different powered question or incomplete observations")
    for group in block["trials"]:
        for r in group:
            if (
                r["steps"] < 0
                or r["steps"] > r["requested_steps"]
                or not 0 <= r["credit"] <= 1
                or bool(r["failures"]) == r["admissible"]
                or any(isinstance(v, float) and not math.isfinite(v) for v in r.values())
            ):
                raise ValueError("Invalid powered measurement")


@dataclass
class Panel:
    folder: Path
    settings: dict
    identity: str
    requests: list

    @classmethod
    def open(cls, root, role, archive, *, create):
        settings = protocol(root, role, archive)
        folder = root / role
        path = folder / "protocol.json"
        if create:
            teachers.persist(path, settings)
        if settings != read(path):
            raise ValueError("Changed powered simulator, inputs or program selection")
        reqs = windows(role, settings["plan"], settings["cfg"], settings["prior"])
        return cls(folder, settings, digest(path), reqs)

    def path(self, i):
        return self.folder / f"window-{i:04d}.json"

    def compute(self, pool, domain, batch):
        jobs = []
        pending = []
        for i, req in batch:
            path = self.path(i)
            if path.exists():
                continue
            spec = specification(self.settings, self.identity, i, req)
            for p in spec["programs"]:
                pair, mount = domain.build(req.window, p)
                for case in spec["conditions"]:
                    jobs.append((pair, mount, req, case, spec, self.settings["plan"]))
            pending.append((path, spec))
        outcomes = iter(pool.map(lambda x: measure(*x), jobs))
        for path, spec in pending:
            trials = [[next(outcomes) for _ in spec["conditions"]] for _ in spec["programs"]]
            block = dict(**spec, trials=trials)
            verify_result(block, spec)
            atomic_json(path, dict(block=block, sha256=fingerprint(block)))
        if next(outcomes, None) is not None:
            raise ValueError("Extra response")

    def fetch(self, i, req):
        data = read(self.path(i))
        block = data["block"]
        if data["sha256"] != fingerprint(block):
            raise ValueError("Different measured response")
        verify_result(block, specification(self.settings, self.identity, i, req))
        return data

    def run(self, workers, domain, *, reserve=750, limit=None):
        requests = self.requests[:limit]
        if not requests or (workers and not 1 <= workers <= 18):
            raise ValueError("Unexpected request or worker count")
        files = []
        steps = count = 0
        with ThreadPoolExecutor(max_workers=workers or 1) as pool:
            for first in range(0, len(requests), 4):
                batch = requests[first : first + 4]
                if workers:
                    if shutil.disk_usage(self.folder).free < reserve * GB:
                        raise ValueError("Protect the disk reserve")
                    self.compute(pool, domain, batch)
                for i, req in batch:
                    data = self.fetch(i, req)
                    files.append(data["sha256"])
                    for group in data["block"]["trials"]:
                        count += len(group)
                        steps += sum(t["steps"] for t in group)
                if first % 20 == 0 or len(files) == len(requests):
                    print(
                        self.settings["role"],
                        len(files),
                        "of",
                        len(requests),
                        count,
                        "trials",
                        steps,
                        "steps",
                        flush=True,
                    )
        if requests == self.requests:
            record = self.folder / "frozen.json"
            result = dict(signature=self.identity, files=files, trials=count, steps=steps)
            if workers:
                teachers.persist(record, result)
            if result != read(record):
                raise ValueError("Changed physical table identity")
        return count, steps

    def blocks(self):
        proof = read(self.folder / "frozen.json")
        steps = trials = 0
        if self.identity != proof["signature"]:
            raise ValueError("Changed physical table signature")
        for (i, req), key in zip(self.requests, proof["files"], strict=True):
            data = self.fetch(i, req)
            if data["sha256"] != key:
                raise ValueError("Changed physical table entry")
            for row in data["block"]["trials"]:
                trials += len(row)
                steps += sum(r["steps"] for r in row)
            yield data["block"]
        if trials != proof["trials"] or steps != proof["steps"]:
            raise ValueError("Wrong powered integration counts")
