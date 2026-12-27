"""Show GPT-OSS a cold contact, four starts, both, or neither. Score only the first word."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.rival import evaluation, league, program
from nanollm.workshop import cache, generate, head, publication, sensors, study


def predict(items, folder, guard, work):
    from nanollm.posttrain import backbone, text
    from nanollm.workshop import blocks

    cfg = sensors.settings()
    _, info, trained = publication.check_bundle(folder, cfg["model"])
    codec = text.Encoding("gpt-oss")
    if head.vocabulary(codec) != info["grammar"]["token_ids"]:
        raise ValueError("Different tokenizer")
    spec = study.settings()
    records = {}
    with blocks.Guard(mib=3840, reserve=6_000_000_000, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss"))
        for p in sensors.PROMPTS:
            path = work / (p + ".json.gz")
            prompts = [v["inputs"][p] for v in items]
            identity = sensors.identity(prompts)
            if not path.exists():
                # No next-token cache needed. The first reply uses only the original prompt.
                ids, lengths = generate.context(codec, prompts)
                x = cache.prefill(net, ids, check, batch=spec["cache"]["batch"])
                check(force=True)
                editor = head.build(net, codec, head.Tuning(**spec["tuning"]))
                policies = {}
                for k in sensors.POLICIES:
                    prob = generate.policy_field(
                        editor,
                        dict(base=None, **trained),
                        [k] * len(items),
                        1,
                        x,
                        lengths,
                        0,
                        1.0,
                        check,
                    )
                    policies[k] = prob[:, : len(program.FAULTS)].tolist()
                    sensors.check(policies[k], len(items))
                del editor, x
                league.store(path, dict(identity=identity, policies=policies))
            records[p] = league.restore(path)
            if records[p]["identity"] != identity:
                raise ValueError("Inconsistent resumed inputs")
            print(p, len(prompts), flush=True)
        print(blocks.stats())
    return records


def provenance():
    return dict(
        script=digest(Path(__file__)),
        analysis=digest(Path(sensors.__file__)),
        inference=study.identity([cache, generate, head, program, publication]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inputs", "predict", "measure", "verify"])
    p.add_argument("--model", type=Path, default=publication.STAGE)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/repairs"))
    p.add_argument("--output", type=Path, default=Path("reports/repair-sensors.json"))
    p.add_argument("--evidence", type=Path, default=Path("reports/repair-sensors.json.gz"))
    p.add_argument("--work", type=Path, default=Path("runs/repair-sensors"))
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    items = sensors.examples(a.dataset)
    if a.mode == "inputs":
        print(
            len(items),
            "first moves",
            sum(r["interpreted"] == r["diagnosis"] for r in items),
            "matched by the table interpreter",
        )
        return
    if a.mode == "predict":
        a.work.mkdir(parents=True, exist_ok=True)
        cache.budget(a.work, a.reserve_gb, 10_000_000)
        league.store(a.work / "origin.json.gz", provenance())
        records = predict(items, a.model, a.guard_service, a.work)
        sensors.measure(items, records)
        league.store(a.evidence, dict(origin=provenance(), records=records))
        print(a.evidence, digest(a.evidence))
        return
    evidence = league.restore(a.evidence)
    if evidence["origin"] != provenance():
        raise ValueError("Different fault probe")
    report = sensors.measure(items, evidence["records"])
    evaluation.publish(a.output, report, verify_only=a.mode == "verify")


if __name__ == "__main__":
    main()
