"""Continue a locked 120B assembly model on atom edits, then play in the simulator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors.torch import load_file

from atompile.fetch import GB, atomic_json, digest
from nanollm.posttrain import boundaries, holdout, progress, runner
from nanollm.posttrain.text import Encoding

from . import questions, select, teachers
from .engine import Engine
from .matches import Arena, Benchmark
from .policy import Batch
from .space import Domain


def primary(plan, root, cfg):
    record = holdout.lock(plan)
    entry = record["alternatives"][record["recommended"]]
    path = plan.root() / entry["phase"] / f"epoch-{entry['epoch']}.safetensors"
    if digest(path) != entry["sha256"] or cfg["version"] != "assembly-v1" or plan.name != "gpt-oss":
        raise ValueError("Invalid initial adapter")
    if (root / "sft/recipe.json").exists() and teachers.load(root / "sft/recipe.json")[
        "base"
    ] != record:
        raise ValueError("Source checkpoint changed")
    return record, path


def files(root, roles):
    return [
        (
            root / "questions" / (role + ".parquet"),
            "train" if role in ("supervision", "play") else role,
        )
        for role in roles
    ]


def read_sets(root, cfg, domain, roles):
    items = {}
    seen = set()
    for role in roles:
        lock = root / "locked.json" if role == "test" else None
        obs = questions.read(cfg, domain, root / "questions", role, lock=lock)
        windows = {r.request.window for r in obs}
        if seen & windows:
            raise ValueError("Repeated operating window across partitions")
        seen.update(windows)
        items[role] = obs
    return items


def cache(plan, root, cfg, *, test=False, reserve_gb=900):
    if reserve_gb < 0:
        raise ValueError("Negative disk reserve")
    primary(plan, root, cfg)
    roles = ["test"] if test else list(questions.ROLES[:-1])
    if test:
        select.verify(root, cfg)
    read_sets(root, cfg, Domain(), roles)
    sources = files(root, roles)
    codec = Encoding(plan.name)
    model = plan.load()
    for path, _ in sources:
        boundaries.prepare(
            model,
            plan.spec.depth,
            plan.budget,
            path,
            plan.args.cache,
            reserve=reserve_gb * GB,
            codec=codec,
        )
    datasets = plan.open(sources)
    print("Assembly prompts", sum(len(d.rows) for d in datasets), flush=True)


def initialize(plan, root, cfg, domain, roles):
    items = read_sets(root, cfg, domain, roles)
    datasets = plan.open(files(root, roles))
    groups = {
        role: Batch(ds, items[role], domain, "cuda")
        for ds, role in zip(datasets, roles, strict=True)
    }
    decoder = plan.decoder(plan.load(), [datasets[0]])
    checks = boundaries.parity(decoder, datasets, all_batches=True)
    tag = "test" if roles == ["test"] else "training"
    atomic_json(root / (tag + "-parity.json"), checks)
    print(
        tag,
        "batches",
        len(checks),
        "max replay error",
        max(x["relative_error"] for x in checks),
        flush=True,
    )
    return decoder, groups


def stage(decoder, phase, groups, setup, arena, benchmark, folder, interval):
    key = progress.initialize(folder, setup)
    engine = Engine(
        decoder, setup["settings"], phase, groups["supervision"], groups["play"], arena, folder, key
    )
    result = runner.optimize(engine, groups["validation"], benchmark, folder, key, interval)
    print("Assembly", phase, result["best"]["epoch"], result["score"], flush=True)


def fit(plan, root, cfg, jobs):
    if (root / "locked.json").exists():
        raise ValueError("This experiment is already locked")
    if not 1 <= jobs <= 12:
        raise ValueError("Expected 1 to 12 workers")
    initial, origin = primary(plan, root, cfg)
    domain = Domain()
    decoder, groups = initialize(plan, root, cfg, domain, list(questions.ROLES[:-1]))
    caches = {role: group.info for role, group in groups.items()}
    with ThreadPoolExecutor(jobs) as workers:
        arena = Arena(domain, cfg, workers)
        benchmark = Benchmark(arena, groups["validation"])
        for phase in ("sft", "rl"):
            folder = root / phase
            source = origin if phase == "sft" else root / "sft/best.safetensors"
            setup = select.recipe(root, cfg, domain, initial, phase, source, caches)
            if not (folder / "result.json").is_file():
                decoder.restore(load_file(source))
                stage(
                    decoder,
                    phase,
                    groups,
                    setup,
                    arena,
                    benchmark,
                    folder,
                    12 if phase == "sft" else 1,
                )
            select.stage(root, phase, setup)
            torch.cuda.empty_cache()
    print(select.verify(root, cfg, create=True))
