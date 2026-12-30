"""Export one-tooth players and verify both heads against the portable game."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone

from . import combination_package as earlier
from . import repair_archive as archive
from . import role_io
from . import tooth_repairer as player

api, b, p = archive.api, archive.b, archive.p
f, fit, w, sh = p.f, p.f.fit, earlier.w, earlier.sh
task, q, g = p.g, p.g.q, p.g.q.game
NAME = "tooth-repairers"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/tooth-repairers.md")
EXPORT = Path("reports/tooth-repairers-export.json")
AUDIT = Path("reports/tooth-repairers-audit.json")


def directory(folder, mode):
    if mode not in task.MODES:
        raise ValueError("Unknown model layout")
    return folder if mode == "guided" else folder / mode


def weights(folder, mode, seed, role):
    return sh.weights(directory(folder, mode), seed, role)


def sources():
    files = {
        "README.md": CARD,
        "settings.json": f.labels.RULES,
        "hardware.json": sh.shims.study.SEAL,
        "shims.json": sh.shims.CONFIG,
        "game.json": b.a.CFG,
        "controls.json": b.RULES,
        "measurements.json": b.sweep.f.REPORTS["train"],
        "teacher.json": b.t.REPORT,
        "inputs.json": b.PLAN,
        "feedback.json": b.REPORT,
        "markers.json": f.query.TOKENS,
        "labels.json": f.labels.TRAIN,
        "evaluation.json": archive.grade.tables.REPORT,
        "observations.json": b.OBS,
        "results.json": archive.grade.OUT,
    }
    for mode in task.MODES:
        root = directory(Path("."), mode)
        files[str(root / "training.json")] = f.REPORTS[mode]
        files[str(root / "choices.json")] = p.PICKS
    return files


def architecture(training, manifest):
    if (
        training["order"] != "ranked"
        or training["mode"] not in task.MODES
        or training["run"]["prefix_plan"]["order"] != "ranked"
    ):
        raise ValueError("Different answer codes")
    return w.architecture(training, manifest) | dict(
        protocol=f.labels.PIN,
        mode=training["mode"],
        order="ranked",
        prompt_module=digest(Path(q.__file__)),
        inference=digest(Path(player.__file__)),
        decoder=digest(Path(task.__file__)),
        designer="Subtract frozen logits in float32. For each tooth take the score at each higher rank minus that at rank zero in float64. Prepend zero for keeping the design.",
        prior="Zero in plain. In guided add max(-8, (best worst prediction - this worst prediction)/150) in squared pN nm. Each prediction adds measured single effects plus imbalance.",
        rule="Use all 17 ranked markers. Take the first maximum among 49 scores. Action 0 keeps the independent design. Other actions change position (action-1)//3 to rank (action-1)%3+1. Use the first maximum of the eight tester residuals. Paths are relative to this file.",
    )


def study():
    dataset = fit.read(archive.RECEIPT)
    results = fit.read(archive.grade.OUT)
    if (
        results["protocol"] != f.labels.PIN
        or dataset["protocol"] != f.labels.PIN
        or dataset["choices"] != digest(p.PICKS)
        or results["choices"] != dataset["choices"]
        or dataset["training"] != digest(f.labels.TRAIN)
        or results["models"] != {m: digest(f.REPORTS[m]) for m in task.MODES}
        or results["observations"] != digest(b.OBS)
        or dataset["sources"]["results.json"] != digest(archive.grade.OUT)
    ):
        raise ValueError("Changed game or policy")
    return dataset, results


def adapters(history):
    out = {
        f"{mode}/{key}": v
        for mode in task.MODES
        for key, v in sh.adapter_hashes(history[mode]).items()
    }
    if len(set(out.values())) != 24:
        raise ValueError("Expected 24 distinct adapters")
    return out


def sample(mode, choices, raw, feedback):
    return player.recorded(choices, raw, feedback, mode, "league", g.SEEDS[0])


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.TOOTH_REPAIRERS or any(
        digest(folder / k) != digest(v) for k, v in sources().items()
    ):
        raise ValueError("Different single-tooth archive")
    dataset, results = study()
    obs = results["observations"]
    choices, _, feedback = p.locked(dataset["choices"], obs)
    raw = p.load()
    history, _ = p.sealed([results["models"][k] for k in task.MODES], obs)
    runs = {k: {"run": record} for k, record in zip(earlier.MODES, choices["runs"], strict=True)}
    for mode in task.MODES:
        path = directory(folder, mode)
        role_io.check_scores(path, history[mode], runs, earlier.MODES)
        if fit.read(path / "architecture.json") != architecture(history[mode], dataset["sha256"]):
            raise ValueError("Different model settings")
        if fit.read(path / "example.json") != sample(mode, choices, raw, feedback):
            raise ValueError("Different worked example")
    adapters(history)
    return stamp


def recover_decisions(db, results):
    blocked = api.source.w.exclusions(db)
    train = list(api.rounds(db, "train", blocked))
    feedback = list(api.source.questions(db, "test"))
    picks, _, raw = api.decisions(db, feedback, blocked, api.nearest(train))
    doc, _, _ = p.locked(results["choices"], results["observations"])
    if picks != doc["picks"] or raw != p.load():
        raise ValueError("Different scores in the One Tooth tables")
    return doc, raw, feedback, train


def build(roots, predictions, dest, seal, manifest, data):
    dataset, results = study()
    if (
        manifest != dataset["sha256"]
        or seal != dataset["choices"]
        or set(roots) != set(task.MODES)
        or len(predictions) != 2
        or len({x.resolve() for x in (*roots.values(), *predictions)}) != 4
    ):
        raise ValueError("Expected both frozen models and two joint submissions")
    db = api.evidence(data, sha256=manifest)
    choices, raw, probes, _ = recover_decisions(db, results)
    history, _ = p.sealed([results["models"][k] for k in task.MODES], results["observations"])
    dest.mkdir()
    for k, src in sources().items():
        w.copy_one(src, dest / k)
    for mode in task.MODES:
        part = directory(dest, mode)
        earlier.store(roots[mode], predictions, part, history[mode], choices)
        atomic_json(part / "architecture.json", architecture(history[mode], manifest))
        atomic_json(part / "example.json", sample(mode, choices, raw, probes))
    record = role_io.finish(dest, integrity.TOOTH_REPAIRERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        adapters=adapters(history),
        sources={k: digest(v) for k, v in sources().items()},
        package=digest(Path(__file__)),
        modules=b.a.modules(w, sh, player, p, f, role_io, earlier, p.audit),
    )


def recover(folder, root, data, manifest, ck):
    db = api.evidence(data, sha256=manifest)
    results = fit.read(folder / "results.json")
    votes, ratings, observations, train = recover_decisions(db, results)
    history, plan = p.sealed([results["models"][k] for k in task.MODES], results["observations"])
    costs = np.array([x.record["costs"] for x in train], dtype=np.int64)
    targets = np.array([x.best for x in train])
    blocked = api.source.w.exclusions(db)
    estimates = np.stack([task.guess(u.probe, blocked)[0] for u in train])
    checks = {}
    for mode in task.MODES:
        part = directory(folder, mode)
        training = history[mode]
        prepared = f.inputs(mode, training["training"], ck)
        if not all(
            np.array_equal(x, y)
            for x, y in zip(
                prepared[3:], (targets, costs, task.prior(mode, estimates, 1)), strict=True
            )
        ):
            raise ValueError("Wrong training answers or estimate")
        models, predictions = earlier.unpack(part, root / mode, training, votes, prepared[2])
        if p.audit.report(models, prepared) != training:
            raise ValueError("CPU training replay changed")
        _, _, context, _ = p.probes.prepare(training, results["observations"], ck)
        raw = p.probes.compare([p.read_once(path, plan, context) for path in predictions])
        if raw != ratings or p.decode(plan, raw)[0] != votes["picks"]:
            raise ValueError("Changed joint predictions")
        checks[mode] = dict(
            training=len(train),
            checks=training["checks"],
            choices=digest(p.PICKS),
            logits=votes["picks"]["logits"] // 2,
        )
    if api.grades(db) != results["results"]:
        raise ValueError("Different paired scores")
    return dict(
        dataset=manifest,
        layouts=checks,
        seeds=list(g.SEEDS),
        predictions=sum(api.COUNTS["decisions"].values()),
        logits=votes["picks"]["logits"],
        scores=digest(archive.grade.OUT),
        questions=len(observations),
    )


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    manifest = fit.read(folder / "architecture.json")["dataset"]
    operators = {}
    for mode in task.MODES:
        part = directory(folder, mode)
        operators[mode] = dict(**role_io.operators(part, ck, skeleton), markers=w.markers(part, ck))
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, manifest, ck)
    return dict(model=stamp, recovery=recovery, operators=operators, package=digest(Path(__file__)))


@torch.no_grad()
def replay(folder, ck, *, sha256=None, guard=False):
    """Replay both models from portable factors. Use a single prefix pass per repeat."""
    stamp = verify(folder, sha256)
    training = fit.read(folder / "training.json")
    votes = fit.read(folder / "choices.json")
    probes = b.observations("test", votes["observations"])
    codec, batch, plan, _ = p.probes.prepare(training, votes["observations"], ck, exhaustive=True)
    if any(run["prefix"]["plan"] != plan for run in votes["runs"]):
        raise ValueError("Different inference inputs")
    required = p.load()
    records = {}
    with p.p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.p.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
        states, now = p.p.enc.common.features(net, batch, plan, check)
        if any(now["sha256"] != run["prefix"]["sha256"] for run in votes["runs"]):
            raise ValueError("Changed test prefix")
        for mode in task.MODES:

            def load(seed, role, view=mode):
                return fit.fit.reader(weights(folder, view, seed, role))

            outputs = p.p.play(net, codec, states, check, load)
            if any(v.tolist() != required[mode + "/" + k] for k, v in outputs.items()):
                raise ValueError("Different readouts after export")
            focused = fit.States(*states.take(slice(0, plan["final_batch"])))
            example = player.single(
                net,
                codec,
                focused,
                0,
                q.TEST[0],
                probes[0],
                mode,
                "league",
                g.SEEDS[0],
                load,
                check,
            )
            expected = fit.read(directory(folder, mode) / "example.json")
            if expected != dict(index=0, **example):
                raise ValueError("Different first action")
            records[mode] = dict(
                choices=digest(p.PICKS),
                prefix=now["sha256"],
                inputs=plan["tokens"]["inputs"],
                columns=plan["columns"],
                predictions=api.COUNTS["decisions"][mode],
                logits=sum(v.numel() for v in outputs.values()),
                example=b.a.stamp(expected),
            )
    return dict(
        model=stamp["sha256"],
        layouts=records,
        questions=api.act.N,
        predictions=sum(t["predictions"] for t in records.values()),
        logits=sum(t["logits"] for t in records.values()),
        package=digest(Path(__file__)),
    )
