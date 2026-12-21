"""Choose three tooth edits after measured revision and compare with matched controls."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import retrofit_study as lab
from nanollm.gears.transfer import read
from nanollm.revision import integrated as game


def adapter(folder):
    manifest = folder / "assembly.json"
    info = read(manifest)
    weights = "adapter_model.safetensors"
    if (
        info["format"] != "assembly-v1"
        or digest(folder / weights) != info["files"][weights]
        or info["choice"] != read(Path("reports/assembly-lock.json"))
    ):
        raise ValueError("Need the locked five-field model")
    return dict(
        model=info["model"],
        revision=info["revision"],
        adapter_sha256=digest(manifest),
        weights_sha256=info["files"][weights],
        checkpoint=info["choice"]["recommended"],
    )


def run(args):
    plan, parent = game.parent()
    recipe = game.prepare(read(game.CONFIG), plan, parent, adapter(args.adapter))
    root = args.root
    sha = lab.write_once(root / "study.json", recipe, create=args.mode == "reference")
    refs = game.references(recipe)
    if args.mode == "reference":
        return game.measure(root, plan, sha, refs, True, args.workers)
    source, _ = game.measure(root, plan, sha, refs, True)
    if args.mode == "predict":
        game.infer(root, plan, recipe, source, args.adapter)
    fields = {str(i): read(root / "fields" / f"{i:03d}.json") for i in range(len(refs))}
    ranks = game.rankings(plan, recipe, source, fields)
    arms = game.proposals(recipe, ranks)
    requested = game.assign(arms, short=True)
    lab.write_once(
        root / "predictions.json",
        dict(study=sha, fields=lab.identity(fields), cuts=ranks, short=len(requested)),
        create=args.mode == "predict",
    )
    if args.mode == "predict":
        print(len(ranks), "requests", len(requested), "distinct short configurations")
        return
    if args.mode == "screen":
        return game.measure(root, plan, sha, requested, True, args.workers)
    short, summary = game.measure(root, plan, sha, requested, True)
    choices = game.pick(arms, short)
    lock = game.lock(recipe, choices, arms, ranks, summary, fields)
    signed = lab.write_once(root / "locked.json", lock, create=args.mode == "qualify")
    final = game.assign(choices, short=False)
    if args.mode == "qualify":
        return game.measure(root, plan, signed, final, False, args.workers)
    long, cycles = game.measure(root, plan, signed, final, False)
    if cycles["build"] != summary["build"]:
        raise ValueError("Different simulators")
    result = game.summarize(plan, recipe, choices, short, long)
    report = dict(
        parent=parent, study=sha, lock=signed, short=summary, cycles=cycles, results=result
    )
    lab.write_once(args.report, report, create=args.mode == "report")
    for k, s in result["policies"].items():
        print(
            k,
            s["overall"]["passed"],
            s["entire_panel"],
            round(s["overall"]["unconditional_delivery"], 6),
        )
    print(result["contrasts"]["integrated_vs_uniform"]["delivery"])
    if args.export:
        from atompile.integrated import build

        build(args.export, plan, recipe, fields, lock, short, long, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("reference", "predict", "screen", "qualify", "report", "verify")
    )
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-assembly"))
    p.add_argument("--root", type=Path, default=game.ROOT)
    p.add_argument("--report", type=Path, default=game.REPORT)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.workers < 1 or args.export and args.mode != "verify":
        p.error("Specify positive workers and export with the verification step")
    run(args)
