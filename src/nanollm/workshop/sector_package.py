"""Publish all twelve Sectors roles and check recovery without cached states."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import integrity
from atompile import sector_tables as table
from atompile import sectors as game
from atompile.fetch import atomic_json, digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint

from . import role_io as io
from . import sector_answers as a
from . import sector_archive as archive
from . import sector_fit as p
from . import sector_player as player
from . import shim_fit as fit
from . import shim_package as sh

NAME = "sector-players"
STAGE = Path("artifacts/experiments") / NAME
EXPORT = Path("reports/sector-players-export.json")
AUDIT = Path("reports/sector-players-audit.json")
CARD = Path("cards/sector-players.md")


def sources():
    return {
        "README.md": CARD,
        "settings.json": a.inputs.RULES,
        "shims.json": sh.shims.CONFIG,
        "hardware.json": sh.shims.study.SEAL,
        "menus.json": a.inputs.PLAN,
        "measurements.json": a.TRAIN,
        "training.json": a.FIT,
        "choices.json": a.CHOICES,
        "evaluation.json": a.TEST,
        "results.json": a.REPORT,
    }


def architecture(training, manifest):
    return sh.architecture(training, manifest) | dict(
        protocol=a.CONFIG,
        menus=a.MENUS,
        prompt_module=digest(Path(game.__file__)),
        inference=digest(Path(player.__file__)),
        width=p.enc.prefix.WIDTH,
        pad_right=199999,
        inference_batch=1,
        training_batch=training["run"]["prefix_plan"]["final_batch"],
        order={mode: game.permutation(mode) for mode in game.MODES},
        interpretation="Read designer letters in the order shown. Use order[mode] to recover the original index. A tester digit always names a physical sector.",
    )


def observation_list(folder, choices):
    obs = fit.read(folder / "observations.json")
    if (
        not isinstance(obs, list)
        or len(obs) != table.STAGES["test"]
        or fingerprint(obs) != choices["observations"]
    ):
        raise ValueError("Changed evaluation observations")
    for x in obs:
        game.validate(x)
    return obs


def example(obs, choices):
    return player.recorded(obs, choices, "league", p.seeds()[0])


def verify(folder, sha256=None):
    stamp = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if stamp.get("experiment") != integrity.SECTOR_PLAYERS or any(
        digest(folder / k) != digest(v) for k, v in sources().items()
    ):
        raise ValueError("Different Sectors package or sources")
    record = fit.read(archive.RECEIPT)
    training, choices, results = map(fit.read, (a.FIT, a.CHOICES, a.REPORT))
    obs = observation_list(folder, choices)
    a.seal("test", digest(a.CHOICES))
    if (
        record["sources"] != {k: digest(v) for k, v in archive.sources().items()}
        or record["protocol"] != a.CONFIG
        or record["menus"] != a.MENUS
        or digest(a.inputs.PLAN) != a.MENUS
        or any(training[k] != v or results[k] != v for k, v in p.binding().items())
        or any(choices[k] != v for k, v in p.request(obs).items())
        or training["run"]["source"] != p.source()
        or results["fit"] != digest(a.FIT)
        or results["choices"] != digest(a.CHOICES)
        or results["test"] != digest(a.TEST)
        or fit.read(folder / "architecture.json") != architecture(training, record["sha256"])
        or fit.read(folder / "example.json") != example(obs, choices)
    ):
        raise ValueError("Unmatched Sectors data, fit or example")
    io.check_scores(folder, training, choices, game.MODES)
    return stamp


def build(root, dest, seal, manifest, data):
    a.seal("test", seal)
    if fit.read(archive.RECEIPT)["sha256"] != manifest:
        raise ValueError("Wrong dataset manifest")
    training = fit.read(a.FIT)
    if fit.read(root / "models/fit.json") != training["run"]:
        raise ValueError("Different Sectors training directory")
    db = table.evidence(data, sha256=manifest)
    obs = [game.observe(r) for r in table.games(db, "test")]
    io.store(root, dest, sources(), game.MODES)
    atomic_json(dest / "observations.json", obs)
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "example.json", example(obs, fit.read(a.CHOICES)))
    record = io.finish(dest, integrity.SECTOR_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={k: digest(v) for k, v in sources().items()},
        adapters=sh.adapter_hashes(training),
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        common=digest(Path(sh.__file__)),
        shared=digest(Path(io.__file__)),
        fit=digest(Path(p.__file__)),
        analysis=digest(Path(table.sector_results.__file__)),
    )


def recover(folder, root, data, manifest, ck):
    """Recover training losses, control decisions, raw logits and the full assessment."""
    db = table.evidence(data, sha256=manifest)
    training, choices, results = [
        fit.read(folder / name) for name in ("training.json", "choices.json", "results.json")
    ]
    rows = list(table.games(db, "train"))
    train = p.Training(
        [game.observe(r) for r in rows], np.asarray([r["passed"] for r in rows], np.uint8)
    )
    obs = observation_list(folder, choices)
    if obs != [game.observe(r) for r in table.games(db, "test")]:
        raise ValueError("Changed deployment menu")
    io.unpack(folder, root, training, choices, game.MODES)
    compare_lock(training, p.audit_fit(root / "models", train, ck))
    replay = p.proposals(root / "predict", train, obs, ck)
    stored = table.decision_rows(db)
    if (
        replay != choices
        or replay["controls"] != stored["controls"]
        or any(
            replay[mode][k] != stored[mode][k] for mode in game.MODES for k in ("logits", "choices")
        )
    ):
        raise ValueError("Different Sectors logits, choices or controls")
    for k, v in table.grade(db).items():
        compare_lock(results[k], v)
    return dict(
        dataset=manifest,
        examples=len(train.obs),
        games=training["checks"],
        predictions=sum(len(q) for m in game.MODES for q in stored[m]["choices"].values()),
        decisions=table.COUNTS["decisions"]["test"],
        choices=digest(a.CHOICES),
        primary=results["primary"],
    )


def check(folder, sha256, data, ck, skeleton):
    stamp = verify(folder, sha256)
    info = fit.read(folder / "architecture.json")
    ops = io.operators(folder, ck, skeleton)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, info["dataset"], ck)
    return dict(model=stamp, recovery=recovery, package=digest(Path(__file__)), **ops)
