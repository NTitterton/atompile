"""Evaluate prior-adjusted tooth choices at the two learned mounts on every locked test."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm import edit_exposure as bias
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import final, matches, outcomes, questions, select, space, teachers


def frequencies(data):
    labels = [tuple(x.program[:2]) for x in data]
    if not labels:
        raise ValueError("No supervised assembly labels")
    patterns = Counter(
        "both" if a and b else "driver" if a else "follower" if b else "stock" for a, b in labels
    )
    return dict(
        count=len(labels),
        types=dict(patterns),
        driver={str(k): v for k, v in sorted(Counter(a for a, _ in labels).items())},
        follower={str(k): v for k, v in sorted(Counter(b for _, b in labels).items())},
    )


def compare(metrics, requests):
    draws = outcomes.resample([r.window.pair for r in requests], label="edit-exposure/v1")
    return {
        policy + "_adjusted_vs_" + control: {
            name: outcomes.paired(values, metrics[policy + "_" + control][name], draws)
            for name, values in metrics[policy + "_adjusted"].items()
        }
        for policy in bias.MODELS
        for control in ("original", "uniform")
    }


def check(row, requests, domain, cfg, i, moves):
    select.check_episode(row, requests, cfg, "test", i, 0)
    trials = row["attempts"]
    if [t["program"] for t in trials] != moves:
        raise ValueError("Changed tooth codes or mount")
    window = requests[i].window
    for trial in trials:
        move = trial["program"]
        pair, mount = domain.build(window, move)
        program = [*move[:2], mount.span, mount.axial, mount.clock]
        mode = dict(pitches=math.lcm(pair.driver.teeth, pair.follower.teeth), dt=cfg["test"]["dt"])
        duty = {**row["request"], **row["request"]["window"]}
        for case, result in zip(row["conditions"], trial["outcomes"], strict=True):
            if result.get("mesh", pair.key) != pair.key:
                raise ValueError("Changed mesh")
            verify_trial(
                result,
                program,
                {"start": 0, **case},
                mode,
                duty,
                follower_teeth=pair.follower.teeth,
            )


def study(base, root, cfg, jobs, verify):
    if not 1 <= jobs <= 12 or cfg["supervision"]["programs"] != 32:
        raise ValueError("Invalid job count or changed teacher slot mixture")
    choice = select.verify(base, cfg)
    folder = base / "test"
    src = folder / "results.json"
    primary = teachers.load(src)
    recipe = teachers.load(folder / "recipe.json")
    source = root / "scores.json"
    domain = space.Domain()
    if (
        primary["choice"] != choice
        or primary["recipe"] != digest(folder / "recipe.json")
        or recipe["simulation"] != teachers.provenance(cfg)
        or recipe["methods"] != list(final.METHODS)
        or recipe["evaluator"] != digest(Path(final.__file__))
    ):
        raise ValueError("Changed full-cycle comparison")
    observations = questions.read(
        cfg, domain, base / "questions", "test", lock=base / "locked.json"
    )
    counts = frequencies(questions.read(cfg, domain, base / "questions", "supervision"))
    requests = [item.request for item in observations]
    moves = bias.distribution(source, base, domain, requests)
    methods = list(moves[0])
    programs = [list(m.values()) for m in moves]
    setup = dict(
        version="edit-exposure-v1",
        parent=digest(src),
        scores=digest(source),
        protocol=digest(Path(__file__)),
        rule=digest(Path(bias.__file__)),
        methods=methods,
        programs=fingerprint(programs),
    )
    if verify and not (root / "recipe.json").is_file():
        raise ValueError("Missing exposure study")
    teachers.persist(root / "recipe.json", setup)
    stamp = digest(root / "recipe.json")
    rows = []
    files = {}
    physical = steps = 0
    with ThreadPoolExecutor(jobs) as pool:
        arena = matches.Arena(domain, cfg, pool)
        for first in range(0, len(requests), 4):
            path = root / f"block-{first:04d}.json"
            ids = list(range(first, min(len(requests), first + 4)))
            spec = programs[first : first + 4]
            old = folder / path.name
            if digest(old) != primary["runs"]["files"][path.name]:
                raise ValueError("Incomplete original control")
            previous = teachers.load(old)["rows"]
            for index, orig in zip(ids, previous, strict=True):
                select.check_episode(orig, requests, cfg, "test", index, 0)
                for policy in bias.MODELS:
                    raw = orig["attempts"][final.METHODS.index(policy)]
                    if raw["program"] != moves[index][policy + "_original"]:
                        raise ValueError("Predictions failed to reproduce the initial comparison")
            if not path.exists() and not verify:
                measured = arena.evaluate("test", requests, ids, spec)
                teachers.persist(
                    path, dict(recipe=stamp, rows=measured, sha256=fingerprint(measured))
                )
            rec = teachers.load(path)
            if rec["recipe"] != stamp or rec["sha256"] != fingerprint(rec["rows"]):
                raise ValueError("Different exposure study")
            for i, row, orig in zip(ids, rec["rows"], previous, strict=True):
                check(row, requests, domain, cfg, i, programs[i])
                for policy in bias.MODELS:
                    raw = orig["attempts"][final.METHODS.index(policy)]
                    if raw != row["attempts"][methods.index(policy + "_original")]:
                        raise ValueError("Repeated baseline differs from original trajectory")
                seen = {}
                for a in row["attempts"]:
                    key = tuple(a["program"])
                    if key not in seen:
                        physical += len(a["outcomes"])
                        steps += sum(t["steps"] for t in a["outcomes"])
                        seen[key] = a
                    elif seen[key] != a:
                        raise ValueError("Repeated assembly reacted differently")
                rows.append(row)
            files[path.name] = digest(path)
            print(len(rows), "of", len(requests), "requests", flush=True)
    results = {}
    metrics = {}
    for i, name in enumerate(methods):
        panel = [{**r, "attempts": [r["attempts"][i]]} for r in rows]
        results[name], metrics[name] = final.describe(domain, panel, requests)
    for m in bias.MODELS:
        if results[m + "_original"] != primary["results"][m]:
            raise ValueError("Changed aggregate outcomes")
    return dict(
        **setup,
        recipe=stamp,
        physical=physical,
        steps=steps,
        results=results,
        comparisons=compare(metrics, requests),
        target_frequencies=counts,
        files=files,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/synthesis"))
    p.add_argument("--root", type=Path, default=Path("runs/edit-exposure"))
    p.add_argument("--config", type=Path, default=Path("configs/synthesis.json"))
    p.add_argument("--report", type=Path, default=Path("reports/edit-exposure.json"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = study(args.base, args.root, teachers.load(args.config), args.workers, args.verify)
    if args.verify and not args.report.exists():
        p.error("Missing exposure report")
    teachers.persist(args.report, out)
    for name, values in out["results"].items():
        print(name, values["changed_teeth"], values["score"], values["pass_count"])
