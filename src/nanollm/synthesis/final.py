"""Score policies locked before test generation on the same full-cycle requests."""

from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm.gears.tandem import composition
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.text import Encoding

from . import fit, matches, outcomes, select, space, teachers

METHODS = (
    "center",
    "uniform",
    "initial",
    "supervised",
    "self_play",
    "supervised_uncut",
    "self_play_uncut",
)
COMPARISONS = (
    ("supervised", "initial"),
    ("self_play", "supervised"),
    *((k, ref) for k in ("supervised", "self_play") for ref in ("center", "uniform", k + "_uncut")),
)
CONDITIONS = ("nominal", "misalignment", "overload", "cold_reversal")


def checkpoint(root, entry):
    path = root / entry["phase"] / f"epoch-{entry['epoch']}.safetensors"
    if digest(path) != entry["sha256"]:
        raise ValueError("Changed locked adapter")
    return path


def export(decoder, cfg, choice, folder, domain):
    """Keep assembly readout metadata separate from the single-action designer."""
    menus = {
        pair: [list(col) for col in domain.choices(pair)]
        for pair in cfg["training_pairs"] + cfg["transfer_pairs"]
    }
    model = choice["model"]
    meta = folder / "assembly.json"
    if not folder.exists():
        decoder.export(folder)
    files = {
        filename: digest(folder / filename)
        for filename in ("adapter_config.json", "adapter_model.safetensors")
    }
    data = dict(
        format=cfg["version"],
        model=model,
        revision=choice["revision"],
        attention=asdict(decoder.spec),
        token_ids=decoder.tokens.tolist(),
        files=files,
        fields=list(space.FIELDS),
        choices=menus,
        choice=choice,
        prompt_template=Encoding(model).render("{{prompt}}"),
    )
    if folder.exists() and not meta.exists():
        # Check the actual exported factors, including zero rows outside the code vocabulary.
        source = load_file(folder / "adapter_model.safetensors")
        for key, value in decoder.weights().items():
            path, side = key.rsplit(".", 1)
            actual = source.pop(f"base_model.model.{path}.lora_{side}.weight")
            if key == "lm_head.B":
                ids = decoder.tokens.cpu()
                if actual.shape[0] != decoder.projection.out_features or torch.count_nonzero(
                    actual.index_fill(0, ids, 0)
                ):
                    raise ValueError("Invalid sparse head")
                actual = actual[ids]
            if not torch.equal(actual, value):
                raise ValueError("The exported factors differ from the chosen checkpoint")
        if source:
            raise ValueError("Unexpected exported parameters")
    teachers.persist(meta, data)
    return dict(**files, **{"assembly.json": digest(meta)})


def proposals(domain, cfg, pool, decoder, paths):
    if pool.role != "test" or set(paths) != {"initial", "supervised", "self_play"}:
        raise ValueError("Wrong final evaluation inputs")
    results = {}
    for label, path in paths.items():
        decoder.restore(load_file(path))
        scores = pool.snapshot(decoder, 1.0)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite joint proposal")
        results[label] = scores.argmax(-1).tolist()
    rows = []
    for i, req in enumerate(pool.request):
        rng = np.random.default_rng(seed(f"{cfg['seed']}/uniform/{i}/{req.window.pair}"))
        uniform = [int(rng.choice(menu)) for menu in domain.choices(req.window.pair)]
        spec = dict(center=list(space.CENTER), uniform=uniform)
        for k, programs in results.items():
            spec[k] = programs[i]
        for k in ("supervised", "self_play"):
            spec[k + "_uncut"] = [0, 0, *spec[k][2:]]
        rows.append([spec[k] for k in METHODS])
    return rows


def simulate(arena, pool, proposals, folder, key, *, chunk=4):
    """Deduplicate identical assemblies within each request. Verify every completed chunk on resume."""
    if len(pool.request) != len(proposals) or not proposals or chunk < 1:
        raise ValueError("Invalid test partition")
    output, files = [], {}
    physical = steps = 0
    for first in range(0, len(proposals), chunk):
        batch = proposals[first : first + chunk]
        ids = list(range(first, first + len(batch)))
        path = folder / f"block-{first:04d}.json"
        signature = fingerprint(dict(key=key, indices=ids, programs=batch))
        if not path.exists():
            rows = arena.evaluate("test", pool.request, ids, batch)
            atomic_json(path, dict(inputs=signature, rows=rows, sha256=fingerprint(rows)))
        data = teachers.load(path)
        rows = data["rows"]
        if data["inputs"] != signature or data["sha256"] != fingerprint(rows):
            raise ValueError("Changed simulation results")
        for row, programs, i in zip(rows, batch, ids, strict=True):
            select.check_episode(row, pool.request, arena.cfg, "test", i, 0)
            if (
                programs != [a["program"] for a in row["attempts"]]
                or len(programs) != len(METHODS)
                or len(row["conditions"]) != len(CONDITIONS)
            ):
                raise ValueError("Incorrect test proposals or conditions")
            seen = {}
            for trial in row["attempts"]:
                p = tuple(trial["program"])
                if p in seen:
                    if trial != seen[p]:
                        raise ValueError("Duplicated input with conflicting measurements")
                else:
                    seen[p] = trial
                    physical += len(trial["outcomes"])
                    steps += sum(s["steps"] for s in trial["outcomes"])
        output.extend(rows)
        files[path.name] = digest(path)
        print(
            "Full cycles", len(output), "/", len(proposals), "unique trials", physical, flush=True
        )
    return output, dict(
        files=files,
        physical=physical,
        steps=steps,
        attempted=len(output) * len(METHODS) * len(CONDITIONS),
    )


def describe(domain, rows, reqs):
    """Describe each policy. Keep control-conditional accuracy separate from pass credit."""
    programs = [r["attempts"][0] for r in rows]
    trials = [p["outcomes"] for p in programs]
    material = [
        composition(*domain.build(req.window, trial["program"]))
        for req, trial in zip(reqs, programs, strict=True)
    ]
    measures = dict(
        robust=[p["utility"] for p in programs],
        nominal=[y[0]["utility"] for y in trials],
        passed=[float(np.mean([s["admissible"] for s in y])) for y in trials],
        complete=[float(np.mean([s["status"] == "completed" for s in y])) for y in trials],
        all_pass=[all(s["admissible"] for s in y) for y in trials],
        delivered=[outcomes.work(y)["unconditional_delivery"] for y in trials],
        mass_da=[m["mass_da"] for m in material],
        atoms=[m["atoms"] for m in material],
    )
    report = matches.summary(rows)
    report.update(
        by_condition={
            name: outcomes.work([y[j] for y in trials]) for j, name in enumerate(CONDITIONS)
        },
        energy=outcomes.work([s for y in trials for s in y]),
        material={k: float(np.mean([m[k] for m in material])) for k in material[0]},
    )
    return report, measures


def compare(stats, requests, indices, tag):
    if not indices:
        raise ValueError("No matched requests")
    strata = [requests[i].window.pair for i in indices]
    draws = outcomes.resample(strata, label="assemblies/" + tag)
    return {
        a + "_vs_" + b: {
            metric: outcomes.paired(
                np.asarray(stats[a][metric])[indices],
                np.asarray(stats[b][metric])[indices],
                draws,
            )
            for metric in stats[a]
        }
        for a, b in COMPARISONS
    }


def summarize(domain, cfg, requests, rows):
    if len(requests) != len(rows):
        raise ValueError("Missing test case")
    stats, results = {}, {}
    for j, name in enumerate(METHODS):
        selected = [{**r, "attempts": [r["attempts"][j]]} for r in rows]
        results[name], stats[name] = describe(domain, selected, requests)
    groups = {"all": list(range(len(rows)))}
    for name, labels in [("familiar", cfg["training_pairs"]), ("reversed", cfg["transfer_pairs"])]:
        groups[name] = [i for i, r in enumerate(requests) if r.window.pair in labels]
    if sorted(groups["familiar"] + groups["reversed"]) != groups["all"]:
        raise ValueError("Misassigned test family")
    contrasts = {k: compare(stats, requests, v, k) for k, v in groups.items()}
    return dict(
        results=results,
        paired=contrasts,
        uncertainty=dict(
            draws=4096, unit="request", separately_within="ordered gear pair", percentiles=[5, 95]
        ),
    )


@torch.no_grad()
def evaluate(plan, root, cfg, jobs, adapter):
    if not 1 <= jobs <= 12:
        raise ValueError("Expected 1 to 12 workers")
    choice = select.verify(root, cfg)
    _, origin = fit.primary(plan, root, cfg)
    if digest(origin) != choice["origin"]:
        raise ValueError("Changed initial adapter")
    paths = {
        "initial": origin,
        **{k: checkpoint(root, v) for k, v in choice["alternatives"].items()},
    }
    domain = space.Domain()
    decoder, groups = fit.initialize(plan, root, cfg, domain, ["test"])
    pool = groups["test"]
    programs = proposals(domain, cfg, pool, decoder, paths)
    decoder.restore(load_file(paths[choice["recommended"]]))
    hashes = export(decoder, cfg, choice, adapter, domain)
    folder = root / "test"
    recipe = dict(
        choice=choice,
        methods=list(METHODS),
        conditions=list(CONDITIONS),
        adapter=hashes,
        requests=digest(root / "questions/test.json"),
        caches=pool.info,
        programs=fingerprint(programs),
        evaluator=digest(Path(__file__)),
        analysis=digest(Path(outcomes.__file__)),
        simulation=teachers.provenance(cfg),
    )
    teachers.persist(folder / "recipe.json", recipe)
    key = digest(folder / "recipe.json")
    # From here on, every candidate is immutable and the integrator runs on the CPU.
    # Free the frozen experts before requesting thousands of long trajectories.
    del decoder
    gc.collect()
    torch.cuda.empty_cache()
    print(
        "Assembly proposals sealed. CUDA bytes reserved", torch.cuda.memory_reserved(), flush=True
    )
    with ThreadPoolExecutor(jobs) as workers:
        arena = matches.Arena(domain, cfg, workers)
        rows, counts = simulate(arena, pool, programs, folder, key)
    report = dict(
        choice=choice,
        recipe=key,
        adapter=hashes,
        runs=counts,
        requests=len(rows),
        **summarize(domain, cfg, pool.request, rows),
    )
    teachers.persist(folder / "results.json", report)
    for name, stats in report["results"].items():
        print(name, stats["score"], stats["pass_count"], stats["all_pass"])
    return report
