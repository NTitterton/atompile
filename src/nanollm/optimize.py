"""Search one operating window under perturbations and export the selected atomistic assembly."""

from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest

from . import guided, replay
from .gears import exchange
from .synthesis import design, questions, space, teachers


def starting_policy(spec, prompt, choices, folder, *, adapter, recorded):
    """Persist just the next-token observation, never load a second model."""
    path = folder / "policy.json"
    if recorded:
        shutil.copyfile(recorded, path)
    elif adapter:
        from .posttrain.inference import Designer

        manifest = adapter / "assembly.json"
        info = teachers.load(manifest)
        pair = spec["window"]["pair"]
        if info["fields"] != list(space.FIELDS) or info["choices"].get(pair) != [
            list(group) for group in choices
        ]:
            raise ValueError("Adapter does not support this pair or edit catalog")
        replay.record(
            Designer.open(adapter, assembly=True),
            "assembly",
            spec,
            prompt,
            replay.groups(choices),
            manifest,
            path,
        )
    else:
        return None
    policy = replay.Recorded.open(path, "assembly", spec)
    policy.validate(prompt, replay.groups(choices))
    return policy


def qualify(candidates):
    """Prefer an admissible nominal run, then more admissible trials, then robust utility."""
    chosen = min(
        candidates, key=lambda v: (-int(v["nominal"]), -v["passed"], -v["utility"], v["codes"])
    )
    return dict(
        program=[int(c[1:]) for c in chosen["codes"]],
        score=chosen["utility"],
        nominal=chosen["nominal"],
        passed=chosen["passed"],
    )


def search(sim, recipe, root, pool):
    """Reconstruct all programs and verify the physical records even on a disk replay."""
    cfg = guided.settings(recipe["inputs"]["plan"])
    req = sim.request
    menus = sim.domain.choices(req.window.pair)
    strategy = recipe["strategy"]
    if strategy == "uniform_adapt":
        prior = [np.full(len(menu), 1 / len(menu)) for menu in menus]
    else:
        path = root / "policy.json"
        if strategy != "model_adapt" or digest(path) != recipe["policy_sha256"]:
            raise ValueError("Changed initial prediction")
        policy = replay.Recorded.open(path, "assembly", recipe["request"])
        prior = guided.priors(menus, policy, recipe["prompt"], cfg)[strategy]
    path = root / "recipe.json"
    if recipe != teachers.load(path):
        raise ValueError("Changed optimization recipe")
    identity = digest(path)
    steps = []
    total = 0

    def measure(stage, rnd, draws):
        nonlocal total
        cases = recipe["conditions"][stage]
        moves = draws[strategy]
        name = f"{stage}-{rnd}.json"
        batches = sim.batch(moves, cases, root, name, identity, pool)
        total += sum(len(outcomes) for outcomes in batches.values())
        scores = {p: space.robustness(rows) for p, rows in batches.items()}
        steps.append(
            dict(
                stage=stage,
                round=rnd + 1,
                metrics_file=name,
                sha256=digest(root / name),
                # Simulation.batch writes results in sorted order, then by condition.
                measurements=[
                    dict(
                        codes=space.program_codes(p),
                        utility=scores[p],
                        nominal=bool(batches[p][0]["admissible"]),
                        passed=sum(bool(row["admissible"]) for row in batches[p]),
                    )
                    for p in sorted(batches)
                ],
            )
        )
        if pool:
            print(stage, rnd + 1, "best robust utility", round(max(scores.values()), 5), flush=True)
        return scores

    trace = guided.optimizer(cfg, req, menus, {strategy: prior}, recipe["seed"], measure)
    selected = trace["selected"][strategy]
    expected = cfg["rounds"] * cfg["width"] * len(recipe["conditions"]["screen"]["trials"])
    expected += cfg["keep"] * len(recipe["conditions"]["refine"]["trials"])
    if "qualification" in recipe["conditions"]:
        nominees = {tuple(item["program"]) for item in selected["finalists"]}
        nominees.add(space.CENTER)
        measure("qualification", 0, {strategy: sorted(nominees)})
        selected = qualify(steps[-1]["measurements"])
        expected += len(nominees) * len(recipe["conditions"]["qualification"]["trials"])
    if total != expected:
        raise ValueError("Unexpected simulation count")
    return dict(recipe_sha256=identity, trials=total, trace=trace, steps=steps, selected=selected)


def solve(
    spec,
    dest,
    *,
    adapter=None,
    recorded=None,
    uniform=False,
    workers=2,
    seed=347,
    rounds=4,
    full_cycle=False,
):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh output directory")
    if sum((adapter is not None, recorded is not None, uniform)) != 1:
        raise ValueError("Choose one adapter, one recorded prediction or a uniform start")
    if not 1 <= workers <= 16 or not 0 <= seed < 2**32 or not 1 <= rounds <= 10:
        raise ValueError("Use 1–16 workers, a 32-bit unsigned seed and 1–10 rounds")
    req = design.validate(spec)
    plan = teachers.load(Path("configs/guided.json"))
    plan["sampling"]["rounds"] = rounds
    plan["seeds"] = [seed]
    guided.settings(plan)
    domain = space.Domain()
    sim = guided.Simulation(domain, req)
    reference = domain.measure((req, space.CENTER, {}, 2, 0.02))
    prompt = questions.prompt(req, reference)
    pair = req.window.pair
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "search"
        root.mkdir()
        policy = starting_policy(
            spec, prompt, domain.choices(pair), root, adapter=adapter, recorded=recorded
        )
        conditions = {k: guided.scenario(plan, req, k) for k in ("screen", "refine")}
        if full_cycle:
            # Keep the refinement perturbations. Never select on the test suite.
            conditions["qualification"] = dict(
                conditions["refine"], pitches=max(int(k[1:]) for k in pair.split("-"))
            )
        recipe = dict(
            version="assembly-search-v1",
            request=spec,
            reference=reference,
            prompt=prompt,
            seed=seed,
            strategy="uniform_adapt" if uniform else "model_adapt",
            policy_sha256=digest(root / "policy.json") if policy else None,
            conditions=conditions,
            inputs=teachers.provenance(plan),
            procedure=digest(Path(__file__)),
            optimizer=digest(Path(guided.__file__)),
        )
        atomic_json(root / "recipe.json", recipe)
        with ThreadPoolExecutor(workers) as pool:
            result = search(sim, recipe, root, pool)
        atomic_json(root / "results.json", result)
        if search(sim, teachers.load(root / "recipe.json"), root, None) != teachers.load(
            root / "results.json"
        ):
            raise ValueError("Inconsistent search replay")
        move = result["selected"]["program"]
        record = dict(
            request=spec,
            selection=recipe["strategy"],
            program=move,
            codes=space.program_codes(move),
            seed=seed,
            rounds=rounds,
            trials=result["trials"],
            full_cycle_selection=full_cycle,
            selected_utility=result["selected"]["score"],
            adapter_sha256=policy.data["adapter_sha256"] if policy else None,
            search_sha256=digest(root / "results.json"),
        )
        driver, follower = pair.split("-")
        _, mount = domain.build(req.window, move)
        output = Path(tmp) / "assembly"
        report = exchange.package(
            output,
            domain.parts[driver][move[0]],
            domain.parts[follower][move[1]],
            mount,
            req,
            provenance=record,
        )
        if full_cycle and report["simulation"]["admissible"] != result["selected"]["nominal"]:
            raise ValueError("Nominal result changed after selection")
        root.rename(output / "search")
        atomic_json(
            output / "design.json", dict(**record, pair_sha256=digest(output / "pair.json"))
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        output.rename(dest)
    return report
