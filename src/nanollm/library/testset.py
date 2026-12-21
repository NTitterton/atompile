"""Run full cycles after locking the GPU predictions. Verify each trajectory before scoring."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import assemblies
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import matches, select, space, teachers

from . import analysis, forecast, physical


def verify_episode(cfg, domain, requests, row, decision, i):
    select.check_episode(row, requests, cfg, "test", i, 0)
    req = requests[i]
    if (
        decision["request"] != req.record()
        or decision["index"] != i
        or [a["program"] for a in row["attempts"]] != decision["programs"]
        or len(row["attempts"]) != len({tuple(p) for p in decision["programs"]})
        or not cfg["size"] <= len(row["attempts"]) <= cfg["size"] + 2
    ):
        raise ValueError("Wrong programs on a reserved request")
    for j, attempt in enumerate(row["attempts"]):
        yield from assemblies.runs(
            cfg,
            domain,
            "test",
            req,
            j,
            attempt,
            "library" if j < cfg["size"] else "additional",
            row["conditions"],
        )


def panel(cfg, domain, requests, proposals, path, key, workers):
    if not requests or len(proposals) != len(requests):
        raise ValueError("Incomplete forecasts")
    counts = dict(
        programs=0,
        physical=0,
        steps=0,
        requested=len(requests) * (cfg["size"] + 2) * len(analysis.LABELS),
    )
    files = {}
    rows = []
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        arena = matches.Arena(domain, cfg, pool)
        for i, entry in enumerate(proposals):
            name = path / f"window-{i:03d}.json"
            signature = fingerprint(dict(panel=key, decision=entry))
            if not name.is_file() and workers:
                (row,) = arena.evaluate("test", requests, [i], [entry["programs"]])
                atomic_json(name, dict(inputs=signature, row=row, sha256=fingerprint(row)))
            rec = physical.read(name)
            row = rec["row"]
            if rec["inputs"] != signature or fingerprint(row) != rec["sha256"]:
                raise ValueError("Changed complete-cycle result")
            for result in verify_episode(cfg, domain, requests, row, entry, i):
                counts["physical"] += 1
                counts["steps"] += result["steps"]
            counts["programs"] += len(row["attempts"])
            files[name.name] = digest(name)
            rows.append(row)
            if (i + 1) % 4 == 0 or i + 1 == len(requests) or i == 0:
                print(
                    "Windows",
                    i + 1,
                    "/",
                    len(requests),
                    counts["physical"],
                    "trials",
                    counts["steps"],
                    "steps",
                    flush=True,
                )
    if (
        counts["programs"] * len(analysis.LABELS) != counts["physical"]
        or counts["requested"] < counts["physical"]
    ):
        raise ValueError("Incorrect test coverage")
    return rows, dict(**counts, blocks=fingerprint(files))


def effort(root):
    costs = {}
    for role in physical.ROLES:
        path = root / role
        frozen = physical.read(path / "frozen.json")
        windows = len(frozen["blocks"])
        programs = motions = steps = 0
        for i, sha in enumerate(frozen["blocks"]):
            block = physical.read(path / f"case-{i:04d}.json")["block"]
            if fingerprint(block) != sha:
                raise ValueError("Changed estimates of training effort")
            programs += len(block["programs"])
            for sequence in block["physical"]:
                motions += len(sequence)
                steps += sum(v["steps"] for v in sequence)
        costs[role] = dict(windows=windows, programs=programs, physical=motions, steps=steps)
    return costs


def training(root):
    phases = {}
    for phase in ("sft", "rl"):
        curve = physical.read(root / phase / "curve.json")
        result = physical.read(root / phase / "result.json")
        stats = {
            key: result[key]
            for key in (
                "updates",
                "train_seconds",
                "tokens",
                "duels",
                "parameters",
                "peak_allocated_gb",
                "cloud_usd",
                "best_update",
            )
        }
        phases[phase] = dict(
            **stats,
            validation=[
                {
                    k: t["validation"][k]
                    for k in ("score", "pass_count", "all_pass", "changed_teeth")
                }
                for t in curve
            ],
        )
    return phases


def evaluate(study, lock, args, *, create):
    root = study.root
    cfg = study.cfg
    path = root / "test"
    domain = space.Domain()
    records, proposals, sealed = forecast.verify(study, lock, domain, args)
    proofs = dict(
        forecast=digest(path / "forecast.json"),
        simulator=teachers.provenance(cfg),
        implementation=digest(Path(__file__)),
        measurements=digest(Path(assemblies.__file__)),
        analysis=digest(Path(analysis.__file__)),
    )
    if create:
        teachers.persist(path / "protocol.json", proofs)
    if physical.read(path / "protocol.json") != proofs:
        raise ValueError("Changed evaluation implementation")
    key = digest(path / "protocol.json")
    rows, costs = panel(
        cfg,
        domain,
        [r.request for r in records],
        proposals,
        path,
        key,
        args.workers if create else 0,
    )
    results = analysis.report(cfg, physical.read(physical.PREVIOUS), records, rows, proposals)
    parity = physical.read(root / "training-parity.json") + physical.read(root / "test-parity.json")
    report = dict(
        version=cfg["version"],
        plan=digest(physical.PLAN),
        choice=lock,
        fixed=physical.read(root / "supervision/frozen.json")["fixed"],
        coverage=physical.read(root / "screen/frozen.json")["selection"],
        fitting=effort(root),
        training=training(root),
        test=costs,
        reference_measurements=len(records),
        adapter=sealed["adapter"],
        protocol=key,
        cache_batches=len(parity),
        max_relative_error=max(x["relative_error"] for x in parity),
        objective=cfg["primary"],
        bootstrap=cfg["bootstrap"],
        **results,
    )
    for dest in (path / "results.json", args.report):
        if create:
            teachers.persist(dest, report)
        if physical.read(dest) != report:
            raise ValueError("Result is inconsistent with physical trajectories")
    for group in ("familiar", "reversed"):
        print(group, results[group]["comparisons"]["recommended-restricted"]["score"], flush=True)
        for name, stats in results[group]["methods"].items():
            print(name, stats["score"], stats["pass_count"], stats["all_pass"])
    return report
