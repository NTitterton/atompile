"""Audit which validation labels the 120B model reproduces given the true prefixes."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league
from nanollm.workshop import (
    assess,
    credit,
    credit_publication,
    credit_test,
    imitation,
    publication,
    study,
)


def predict_credit(root, out, training, check):
    from nanollm.posttrain import backbone, text
    from nanollm.workshop import blocks, head, supervised

    origin, weights = credit_test.prepare(root, out, load=True)
    spec = study.settings()
    codec = text.Encoding("gpt-oss")
    with league.lock(root / "cache", verify=True):
        data, parts = supervised.open_parts(root / "cache", training, codec)
        recipe = publication.load(root / "supervised/recipe.json")
        if parts != recipe["cache"] or [i for _, _, i in data["validation"]] != imitation.ids():
            raise ValueError("Changed validation cache or decision order")
        check()
        net = blocks.Weights(backbone.checkpoint("gpt-oss"))
        editor = head.build(net, codec, head.Tuning(**spec["tuning"]))
        observed = {}
        for slot, name in credit_test.SLOTS.items():
            editor.restore(weights[slot])
            observed[slot] = imitation.conditional(
                editor, data["validation"], spec["supervise"]["microbatch"], check
            )
            print(name, len(observed[slot]), flush=True)
    return dict(
        origin=origin,
        script=digest(Path(__file__)),
        probe=digest(Path(imitation.__file__)),
        policies=observed,
    )


def credit_results(data, points, fits, origin):
    if (
        data["origin"] != origin
        or data["script"] != digest(Path(__file__))
        or data["probe"] != digest(Path(imitation.__file__))
    ):
        raise ValueError("Different credit policies or diagnostic")
    result = imitation.measure(points, imitation.ids(), data["policies"])
    # The original validation checker expects the first two inference slots.
    # Both supervised fits use the final epoch. Preference has no epoch selection.
    final = {}
    for name, path in fits.items():
        if digest(path) != origin["training"][name]:
            raise ValueError("Changed masked training history")
        final[name] = publication.load(path)["epochs"][-1]
    imitation.check_selection(result, dict(epochs=[final["random"]], selected=final["gain"]))
    return dict(
        observations=fingerprint(data), checkpoints=origin, results=credit_test.named(result)
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "measure", "verify"))
    cli.add_argument("--training", type=Path, default=study.ROOT)
    cli.add_argument("--rivals", type=Path, default=game.RUNS)
    cli.add_argument("--credit", action="store_true", help="Probe Random, Gain and Preference")
    cli.add_argument("--filtered", type=Path, default=credit.ROOT)
    cli.add_argument("--evidence", type=Path)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/rivals"))
    cli.add_argument("--model", type=Path)
    cli.add_argument("--dataset-sha256")
    cli.add_argument("--model-sha256")
    a = cli.parse_args()
    bundle = credit_publication if a.credit else publication
    a.model = a.model or bundle.STAGE
    a.evidence = a.evidence or (
        Path("reports/repair-credit-imitation.json.gz") if a.credit else imitation.EVIDENCE
    )
    a.report = a.report or (
        Path("reports/repair-credit-imitation.json") if a.credit else imitation.REPORT
    )
    portable = bool(a.dataset_sha256 or a.model_sha256)
    if portable and (not a.dataset_sha256 or not a.model_sha256 or a.stage != "verify"):
        cli.error("Use verify with both public manifest digests")
    if a.stage == "predict":
        from nanollm.workshop import blocks

        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
            if a.credit:
                result = predict_credit(a.training, a.filtered, a.rivals / "training", check)
            else:
                result = imitation.predict(a.training, a.rivals / "training", check)
            league.store(a.evidence, result)
            print(blocks.stats())
        return
    if portable:
        bundle.check_bundle(a.model, a.model_sha256)
        origin = publication.load(a.model / "selection.json")["models"]
        if a.credit:
            selected = {k: a.model / "training" / f"{k}.json" for k in credit.NAMES[:2]}
        else:
            selected = publication.load(a.model / "supervised.json")
        points = imitation.published(Snapshot(a.dataset, sha256=a.dataset_sha256))
    else:
        if a.credit:
            origin, _ = credit_test.prepare(a.training, a.filtered, load=False)
            selected = {k: a.filtered / k / "fit.json" for k in credit.NAMES[:2]}
        else:
            origin, _ = assess.preparation(a.training, load=False)
            selected = publication.load(a.training / "supervised/supervised.json")
        points = imitation.measured(a.rivals)
    analyze = credit_results if a.credit else imitation.analysis
    report = analyze(league.restore(a.evidence), points, selected, origin)
    league.ensure(a.report, report, verify=a.stage == "verify")
    for name, stats in report["results"].items():
        print(name, {k: (v["complete"], v["n"]) for k, v in stats.items()})


if __name__ == "__main__":
    main()
