"""Check all three-seed designers independently of their testers, then pack the CPU controls."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import coordinate_export as simple
import cycle_trials as tables
import stress_fit as fit
import stress_results as scoring

from atompile.fetch import digest
from nanollm.gears import coordinate_picker as pick


def run(a):
    cfg, arch = fit.settings(a)
    fits = fit.run(a, True)
    scoring.check_inputs(a, [a.stage])
    roles = simple.inputs(a)
    label = a.reports / f"stress-{a.stage}.json"
    table = a.reports / f"stress-{a.stage}-choices.csv.gz"
    frozen = fit.panel.read(label)
    choices = list(tables.rows(tables.read(table, frozen["choices"])))
    target = a.reports / f"stress-{a.stage}-export.json"
    result = dict(
        stage=a.stage,
        protocol=fit.PIN,
        seeds=cfg["seeds"],
        training=digest(fit.report(a)),
        predictions=digest(label),
        script=digest(Path(__file__)),
        implementation=digest(Path(simple.__file__)),
        reader=digest(Path(pick.__file__)),
        tolerance=simple.TOLERANCE,
        policies={},
    )
    if not a.verify:
        a.weights.mkdir(exist_ok=True, parents=True)
        a.portable.mkdir(exist_ok=True, parents=True)
    for mode in cfg["designers"]:
        spec = arch["variants"][mode]
        batches = {
            k: fit.initial.model.Batch.read(rows, h if spec["states"] else None, spec)
            for k, (rows, _, h) in roles.items()
        }
        for arm in cfg["opponents"]:
            key = f"{mode}.{arm}"
            nets = {s: fit.restore(a, cfg, arch, fits[f"{key}.{s}"])[0] for s in cfg["seeds"]}
            raw = simple.combine(mode, nets).serialize()
            sha = hashlib.sha256(raw).hexdigest()
            path = a.weights / f"turn-{a.stage}-{mode}-{arm}.safetensors"
            if not a.verify and not path.exists():
                with path.open("xb") as f:
                    f.write(raw)
            model = pick.CoordinatePicker.open(path, mode=mode, sha256=sha)
            checks = {}
            errors = []
            for role, (rows, _, h) in roles.items():
                saved = [r for r in choices if r["role"] == role]
                if [r["id"] for r in rows] != [r["id"] for r in saved]:
                    raise ValueError("Shuffled evaluation prompts")
                checks[role], err = simple.compare(
                    model,
                    key,
                    nets,
                    rows,
                    saved,
                    h.numpy() if spec["states"] else None,
                    batches[role],
                )
                errors.append(err)
            result["policies"][key] = dict(
                file=path.name, bytes=len(raw), sha256=sha, checks=checks
            )
            print(key, sha, max(errors), flush=True)
    original = a.reports / f"coordinates-{a.stage}-export.json"
    first = fit.panel.read(original)
    if (
        first["reader"] != result["reader"]
        or first["script"] != result["implementation"]
        or first["stage"] != a.stage
    ):
        raise ValueError("Incompatible supervisor or reader")
    result["controls"] = digest(original)
    all_models = {**first["policies"], **result["policies"]}
    for name, record in all_models.items():
        if name.startswith("geometry."):
            file = f"turn-{a.stage}-geometry-{name.split('.')[1]}.safetensors"
            if file != record["file"] or record["bytes"] != 58156:
                raise ValueError("Wrong coordinate control")
            player = pick.CoordinatePicker.open(
                a.weights / file, mode="geometry", sha256=record["sha256"]
            )
            portable = a.portable / file
            if not a.verify and not portable.exists():
                with portable.open("xb") as f:
                    f.write(player.serialize())
            if digest(portable) != record["sha256"]:
                raise ValueError("Changed portable model")
    if a.verify:
        if fit.panel.read(target) != result:
            raise ValueError("Different stress export")
    else:
        fit.panel.source.write_once(target, result)
    print("verified", len(result["policies"]), digest(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("--weights", type=Path, default=Path("artifacts/coordinate-policies"))
    p.add_argument("--portable", type=Path, default=Path("weights"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(
        t.resolve().is_relative_to(source.resolve())
        for t in (args.weights, args.portable)
        for source in (args.cache, args.runs, args.reports, args.out)
    ):
        p.error("Use separate directories for input and output")
    fit.labels.prepare()
    run(args)
