"""Train and seal joint tooth and mounting choices. Test archives are never opened here."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joint_forecast as forecast
import joint_launch as lab
import joint_records as rec
import numpy as np

from atompile.fetch import digest
from nanollm.gears import joint
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_picker as jp
from nanollm.gears import joint_trials as trial
from nanollm.gears.tournament import fingerprint


def artifact(name):
    if name not in joint.LIBRARIES:
        raise ValueError("Unknown edit library")
    return Path("weights") / f"joint-{name}.safetensors"


@dataclass
class Designs:
    features: jp.Inputs
    rows: list
    book: list
    study: dict
    indices: dict

    @classmethod
    def read(cls):
        bank = forecast.check_receipt(jm.TABLE, forecast.FORECAST)
        rows, h = jm.questions()
        records, book = forecast.read()
        if rows != records:
            raise ValueError("Changed placement order")
        codes = np.array([[jm.ta.CODES.index(c) for c in r["codes"]] for r in book])
        features = jp.observe(bank, [q["prompt"] for q in rows], h, codes)
        study = joint.settings()
        idx = {k: trial.indices(rows, k, study) for k in trial.STAGES}
        return cls(features, rows, book, study, idx)


def credit(stage):
    if stage not in ("train", "validation"):
        raise ValueError("Only train and validation measurements are available to the fitter")
    panel, archive = lab.read(stage)
    values = np.asarray(
        [
            [
                [z["credit"] for z in archive[i, m, code]["results"].values()]
                for m, code in enumerate(panel.proposals[i]["codes"])
            ]
            for i in panel.indices
        ]
    )
    if values.shape != (len(panel.indices), joint.N, 4):
        raise ValueError("Missing full-turn return")
    trial.utility(values)
    return values


def sources(data):
    files = [
        Path(__file__),
        Path(jp.__file__),
        Path(lab.__file__),
        Path(forecast.__file__),
        Path("src/nanollm/posttrain/joint_policy.py"),
    ]
    return dict(
        protocol=joint.PIN,
        menu=joint.MENU_PIN,
        placements=digest(forecast.MOUNTS),
        training=digest(lab.report("train")),
        validation=digest(lab.report("validation")),
        code={p.name: digest(p) for p in files},
        inputs=[
            jm.ta.array_key(x)
            for x in (data.features.request, data.features.state, data.features.assemblies)
        ],
    )


def inputs_for(data, stage, values, library):
    x = data.features.take(data.indices[stage])
    credit = values[stage][:, joint.LIBRARIES[library]]
    return x, credit


def counts(cfg):
    fits = len(joint.LIBRARIES) * len(jp.SEEDS)
    fit = cfg["updates"]["supervised"] * fits
    rl = cfg["updates"]["reinforcement"] * fits
    samples = rl * cfg["minibatch"] * cfg["samples"]
    return dict(
        supervised_steps=fit * 2,
        supervised_presentations=fit * cfg["minibatch"] * 2,
        direct_steps=rl,
        direct_decisions=samples,
        designer_steps=2 * rl,
        tester_steps=2 * rl,
        designer_decisions=2 * samples,
        tester_decisions=2 * samples,
        shared_games=samples,
        historical_games=samples * 2,
        total_optimizer_steps=fit * 2 + 5 * rl,
    )


def train(data, values, library):
    from nanollm.posttrain import joint_policy as policy

    cfg = data.study["training"]
    if (
        tuple(cfg["seeds"]) != jp.SEEDS
        or cfg["width"] != jp.WIDTH
        or not cfg["readout"] == cfg["context"] == jp.COMPACT
    ):
        raise ValueError("Wrong architecture or seed set")
    inputs, returns = inputs_for(data, "train", values, library)
    normalize = inputs.normalize()
    fit = policy.Batch.build(inputs, returns, library, normalize)
    validation = policy.Batch.build(
        *inputs_for(data, "validation", values, library), library, normalize
    )
    outcomes = {key: [] for key in jp.RULES}
    histories = {}
    for seed in jp.SEEDS:
        history = {}
        for state in (True, False):
            weights, trace = policy.fit(fit, validation, seed, cfg, state=state)
            history.update(trace)
            for role, tensors in weights.items():
                jp.checked(tensors, jp.dimensions(role))
                outcomes[role].append(tensors)
        histories[str(seed)] = history
        print(library, seed, {k: v["selected"] for k, v in history.items()}, flush=True)
    return jp.Players.stack(library, normalize, outcomes), histories


def fixed(values, library):
    ids = joint.LIBRARIES[library]
    scores = trial.utility(values["train"][:, ids]).mean(0)
    return ids[int(scores.round(10).argmax())]


def choices(inputs, model, constant):
    library = model.library
    ids = np.asarray(joint.LIBRARIES[library])
    if constant not in ids:
        raise ValueError("Missing training control")
    n = len(inputs.request)
    out = dict(
        intact=np.zeros(n, dtype=int),
        first_edit=np.full(n, ids[1]),
        estimated=ids[jp.physical(inputs.arrays(library)[2])],
        fixed=np.full(n, constant),
    )
    for role in jp.RULES[:4]:
        out[role] = model.choose(inputs, policy=role)
    return out


def stats(y):
    return dict(
        utility=round(float(trial.utility(y).mean()), 10),
        delivery=round(float(y.mean()), 10),
        worst=round(float(y.min(-1).mean()), 10),
    )


def check_history(model, inputs, values, histories, protocol):
    """Each saved seed must recover its own selected validation score and earliest peak."""
    expected = {"supervised", "no_state_supervised", "direct", "league", "no_state"}
    if set(histories) != set(map(str, jp.SEEDS)):
        raise ValueError("Missing training seed")
    for seed in jp.SEEDS:
        history = histories[str(seed)]
        if set(history) != expected:
            raise ValueError("Missing method")
        for role, r in history.items():
            trace = r["history"]
            n = protocol["updates"][
                "supervised" if role.endswith("supervised") else "reinforcement"
            ]
            best = max(trace, key=lambda z: z["validation"])
            if (
                [x["update"] for x in trace]
                != list(range(protocol["save_every"], n + 1, protocol["save_every"]))
                or best["update"] != r["selected"]
                or best["validation"] != r["score"]
            ):
                raise ValueError("Different model selection")
            if role == "no_state_supervised":
                continue
            pred = model.choose(inputs, policy=role, seed=seed)
            score = trial.utility(values[np.arange(len(pred)), pred]).mean()
            if abs(score - r["score"]) > 1e-10:
                raise ValueError(f"Wrong validation score for {model.library} {seed} {role}")


def summarize(data, values, model, history):
    train = data.features.take(data.indices["train"])
    for k, t in zip(("center", "scale"), train.normalize(), strict=True):
        if not np.array_equal(t, model._weights[k]):
            raise ValueError("State normalization differs")
    library = model.library
    constant = fixed(values, library)
    result = {}
    for stage, y in values.items():
        x = data.features.take(data.indices[stage])
        if stage == "validation":
            check_history(model, x, y, history, data.study["training"])
        grades = choices(x, model, constant)
        result[stage] = {
            k: dict(**stats(y[np.arange(len(y)), idx]), decisions=fingerprint(idx.tolist()))
            for k, idx in grades.items()
        }
    return dict(fixed=constant, scores=result)


def load_model(library, info):
    path = artifact(library)
    item = info["models"][library]
    return jp.Players.open(path, library=library, sha256=item["sha256"])


def fit(data, verify, repeat):
    if not verify or repeat:
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    if verify:
        saved = rec.load(lab.FIT)
    elif any(p.exists() for p in (lab.FIT, *map(artifact, joint.LIBRARIES))):
        raise FileExistsError("Use --verify on a completed study")
    values = {s: credit(s) for s in ("train", "validation")}
    proof = dict(
        source=sources(data),
        training=data.study["training"],
        counts=counts(data.study["training"]),
        torch=saved["torch"] if verify else str(torch.__version__),
        request=list(jp.CONTEXT),
        features=list(jp.FEATURES),
        models={},
    )
    for library in joint.LIBRARIES:
        path = artifact(library)
        if not verify or repeat:
            model, history = train(data, values, library)
            if not verify:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(model.serialize())
                model = jp.Players.open(path, library=library, sha256=digest(path))
            else:
                restored = load_model(library, saved)
                if any(
                    not np.array_equal(v, restored._weights[k]) for k, v in model._weights.items()
                ):
                    raise ValueError("Different weights in the repeat")
        else:
            model = load_model(library, saved)
            history = saved["models"][library]["history"]
        proof["models"][library] = dict(
            sha256=digest(path),
            bytes=path.stat().st_size,
            history=history,
            **summarize(data, values, model, history),
        )
    rec.ensure(lab.FIT, proof, not verify)
    print(digest(lab.FIT), proof["counts"])


def decisions(data, info):
    if info["source"] != sources(data):
        raise ValueError("Different candidate inputs")
    ix = data.indices["test"]
    test = data.features.take(ix)
    rows = [dict(id=data.rows[i]["id"]) for i in ix]
    for library in joint.LIBRARIES:
        model = load_model(library, info)
        predictions = choices(test, model, info["models"][library]["fixed"])
        if list(predictions) != data.study["controls"]:
            raise ValueError("Changed players")
        for j, row in enumerate(rows):
            row[library] = {k: int(v[j]) for k, v in predictions.items()}
    return dict(source=lab.prerequisites(), rows=rows, decisions=fingerprint(rows))


def seal(data, verify):
    doc = decisions(data, rec.load(lab.FIT))
    rec.ensure(lab.LOCK, doc, not verify)
    lab.selections(data.rows, data.study)
    print(digest(lab.LOCK), len(doc["rows"]) * len(joint.LIBRARIES) * len(data.study["controls"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "seal"))
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--verify", action="store_true")
    opts.add_argument(
        "--repeat",
        action="store_true",
        help="Refit and compare exact weights on the original training host",
    )
    args = p.parse_args()
    design = Designs.read()
    if args.stage == "fit":
        fit(design, args.verify or args.repeat, args.repeat)
    elif args.repeat:
        p.error("Only the training stage can be repeated")
    else:
        seal(design, args.verify)
