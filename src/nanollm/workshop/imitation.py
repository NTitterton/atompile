"""Separate reproduction of unchanged and beneficial commands on the validation seed."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, label_report, league, program, targets

from . import assess, examples, head, study, supervised

EVIDENCE = Path("reports/repair-imitation.json.gz")
REPORT = Path("reports/repair-imitation.json")


def ids():
    """The split is by trajectory seed, including every arm and trajectory."""
    cfg = game.settings()["training"]
    return [
        f"{seed}.{arm}.{r:03}.{lane}"
        for seed, arm in examples.units()
        if examples.split(seed) == "validation"
        for r in range(cfg["rounds"])
        for lane in range(len(game.openings()))
    ]


def measured(root):
    for seed, arm in examples.units():
        if examples.split(seed) == "validation":
            for _, _, trials, runs in targets.replay(root, seed, arm):
                for t, z in zip(trials, runs, strict=True):
                    yield label_report.compare(t, z)


def published(db):
    for block in db.batches("targets", "validation"):
        yield from block.to_pylist()


def group(row):
    delta = row["score"] - row["parent_score"]
    if not math.isfinite(delta) or row["reuse"] not in ("parent", "winner", "new"):
        raise ValueError("Invalid command evidence")
    if row["reuse"] == "parent":
        if delta != 0:
            raise ValueError("An identical installation cannot have a different score")
        return "unchanged"
    if delta > 0:
        return "improved"
    return "worse" if delta < 0 else "tied"


@torch.no_grad()
def conditional(editor, items, size, check, *, reader=supervised.read):
    """Each probability conditions on the recorded prefix, even following a mismatch."""
    rows = {}
    for chunk in supervised.chunks(items, size):
        check()
        x, lengths, answers = reader(chunk, editor.tokens.device)
        scores = editor.multi(x, lengths)
        losses = supervised.losses(scores, answers).tolist()
        tops = scores.argmax(-1).tolist()
        for (_, _, key), answer, pred, loss in zip(
            chunk, answers.tolist(), tops, losses, strict=True
        ):
            if key in rows:
                raise ValueError("Repeated validation decision")
            rows[key] = dict(target=str(program.Edit(*answer)), argmax=pred, nll=loss)
    return rows


def predict(root, training, check):
    from nanollm.posttrain import backbone, text

    from . import blocks

    origin, weights = assess.preparation(root, load=True)
    spec = study.settings()
    codec = text.Encoding("gpt-oss")
    with league.lock(root / "cache", verify=True):
        data, parts = supervised.open_parts(root / "cache", training, codec)
        recipe = json.loads((root / "supervised/recipe.json").read_bytes())
        if parts != recipe["cache"] or [i for _, _, i in data["validation"]] != ids():
            raise ValueError("Expected the supervised cache and its validation order")
        check()
        net = blocks.Weights(backbone.checkpoint("gpt-oss"))
        editor = head.build(net, codec, head.Tuning(**spec["tuning"]))
        observed = {}
        for name in assess.names():
            if weights[name] is not None:
                editor.restore(weights[name])
            observed[name] = conditional(
                editor, data["validation"], spec["supervise"]["microbatch"], check
            )
            print(name, len(observed[name]), flush=True)
    return dict(origin=origin, plan=study.PIN, script=digest(Path(__file__)), policies=observed)


def counts(rows):
    if not rows:
        return dict(n=0, complete=0, correct_after_diagnosis=0, nll=None, fields={})
    n = len(rows)
    hits = []
    losses = []
    for r in rows:
        target = program.Edit.parse(r["target"]).values
        pred = program.Edit(*r["argmax"]).values
        if len(r["nll"]) != len(program.FIELDS) or any(
            not math.isfinite(v) or v < 0 for v in r["nll"]
        ):
            raise ValueError("Expected six nonnegative losses")
        hits.append([i == j for i, j in zip(target, pred, strict=True)])
        losses.append(r["nll"])
    return dict(
        n=n,
        complete=sum(map(all, hits)),
        correct_after_diagnosis=sum(all(hit[1:]) for hit in hits),
        nll=math.fsum(map(math.fsum, losses)) / (n * len(program.FIELDS)),
        fields={
            name: dict(correct=sum(x[j] for x in hits), nll=math.fsum(x[j] for x in losses) / n)
            for j, name in enumerate(program.FIELDS)
        },
    )


def measure(points, expected, policies):
    keys = list(expected)
    labels = {k: [] for k in ("unchanged", "improved", "tied", "worse")}
    by_id = {}
    for p in points:
        k = p["id"]
        if k in by_id:
            raise ValueError("Repeated label")
        by_id[k] = p["command"]
        labels[group(p)].append(k)
    if len(keys) != len(by_id) or set(keys) != by_id.keys() or set(policies) != set(assess.names()):
        raise ValueError("Incomplete validation panel")
    result = {}
    for name, records in policies.items():
        if {k: r["target"] for k, r in records.items()} != by_id:
            raise ValueError("Predictions and targets are unpaired")
        result[name] = {
            tag: counts([records[i] for i in subset])
            for tag, subset in dict(all=keys, **labels).items()
        }
    return result


def check_selection(result, imitation):
    for name, epoch in [("base", imitation["epochs"][0]), ("sft", imitation["selected"])]:
        known = epoch["validation"]
        probe = result[name]["all"]
        if (
            probe["complete"] != known["complete"]
            or probe["n"] != known["examples"]
            or not math.isclose(probe["nll"], known["nll"], abs_tol=1e-6)
            or any(
                probe["fields"][k]["correct"] != known["fields"][k]["correct"]
                or not math.isclose(
                    probe["fields"][k]["nll"], known["fields"][k]["nll"], abs_tol=1e-6
                )
                for k in program.FIELDS
            )
        ):
            raise ValueError("Did not reproduce the supervised validation results")


def analysis(data, points, imitation, origin):
    if (
        data["plan"] != study.PIN
        or data["origin"] != origin
        or data["script"] != digest(Path(__file__))
    ):
        raise ValueError("Different probe or checkpoints")
    results = measure(points, ids(), data["policies"])
    check_selection(results, imitation)
    return dict(observations=fingerprint(data), checkpoints=origin, results=results)
