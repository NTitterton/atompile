"""Check and query the public Inspection Players archive with CPU libraries alone."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import inspection_duel as api
from . import integrity
from . import pattern_releases as checks
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
NAME = "inspection-players"
DOCS = ("learning", "prompts", "fit", "plan", "initial", "choices")
KEYS = tuple(name for name in c.WIDTH if name != "base")
ENTRIES = len(p.CASES) * m.N
PREDICTIONS = ENTRIES * len(c.WIDTH)


def files(reports):
    return {
        "README.md": Path("cards/inspection-players.md"),
        "rules-one-inspection.json": p.SPEC,
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "inspection_package.py",
            "reader": checks.MODULES / "inspection_duel.py",
            "actions": Path("src/atompile/inspection_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "inspection_players.py",
            "fit": checks.MODULES / "inspection_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown inspection adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def logits(folder, case, j):
    if case not in p.CASES or type(j) is not int or j not in c.GROUPS:
        raise ValueError("Unknown readout block")
    return folder / "logits" / f"{case}-{j}.safetensors"


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.INSPECTION_PLAYERS:
        raise ValueError("Expected the Inspection Players model")
    return stamp


def priors(folder):
    return api.Priors.unpack(
        read(folder / "statistics.json"), read(folder / "inspection-training.json")
    )


def questions(folder):
    rows = read(folder / "questions.json")
    if type(rows) is not list or len(rows) != m.N:
        raise ValueError("Expected the original 2,048 drafts")
    words, seen = [], []
    for i, row in enumerate(rows):
        if type(row) is not dict or set(row) != {"id", "draft", "initial", "passed"}:
            raise ValueError("Unexpected question fields")
        status = m.state(row["initial"])
        if (
            m.index(row["id"]) != i
            or type(row["passed"]) is not int
            or row["passed"] != int(np.count_nonzero(status))
        ):
            raise ValueError("Changed question order or start count")
        words.append(row["draft"])
        seen.append(status)
    seen = np.stack(seen)
    p.r.check(words, seen, False)
    if (
        words != read(folder / "inspection-drawings.json")["drafts"]
        or api.dev.mark(seen) != read(folder / "inspection-choices.json")["seen"]
    ):
        raise ValueError("Changed published draft or observations")
    return rows


def request(rows, i, case):
    if case not in p.CASES or len(rows) != m.N:
        raise ValueError("Missing inspection inputs or unknown case")
    row = rows[m.index(i)]
    shifted = rows[(i + 1) % m.N]["initial"] if case == "shifted" else None
    return api.question(row["draft"], row["initial"], shifted=shifted)


def scores(folder, case, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, case, j))
    c.check_scores(values, p.WIDTH)
    return values


def single(folder, rows, index, policy, seed, case):
    """Called only after authenticating the archive. No inspection answers are needed."""
    req = request(rows, index, case)
    j, i = divmod(index, p.WIDTH)
    values = api.select(scores(folder, case, j), policy, seed)
    one = {k: v[i : i + 1] for k, v in values.items()}
    return dict(index=index, **api.describe(req, policy, seed, one, priors(folder)))


def recorded(folder, index=0, policy="league", seed=None, *, case="observed", sha256=None):
    """Replay a designer and a tester from the model archive without PyTorch."""
    api.required(policy, seed)
    record = receipt(folder, sha256)
    return dict(
        model=record["sha256"], **single(folder, questions(folder), index, policy, seed, case)
    )


def paths(folder, training):
    files = {}
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = weights(folder, name)
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed inspection projection")
        files[name] = (role, path, pin)
    if len({h for _, _, h in files.values()}) != len(KEYS):
        raise ValueError("Duplicate inspection adapter")
    return files


def binding(training, choices):
    prefixes = {}
    scores = {}
    for case in p.CASES:
        for j, block in zip(c.GROUPS, choices["runs"][case][0], strict=True):
            if block["case"] != case or block["part"] != j:
                raise ValueError("Changed block order")
            key = f"{case}-{j}"
            prefixes[key] = block["prefix"]["sha256"]
            scores[key] = block["scores"]
    return dict(
        inputs=ENTRIES,
        predictions=PREDICTIONS,
        logits=c.TOTAL,
        revision=training["plan"]["revision"],
        tokenizer=training["plan"]["tokenizer"],
        prefixes=prefixes,
        scores=scores,
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "gear-inspections-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = read(folder / "inspection-fit.json")
    choices = read(folder / "inspection-choices.json")
    hashes = {k: h for k, (_, _, h) in paths(folder, training).items()}
    meta = read(folder / "architecture.json")
    expected = binding(training, choices)
    if (
        not checks.same(folder, sources)
        or any(data["sources"][k] != v for k, v in sources.items() if k != "README.md")
        or exported
        != dict(model=stamp, dataset=data["sha256"], sources=sources, adapters=hashes, **code)
        or meta["dataset"] != data["sha256"]
        or meta["revision"] != training["plan"]["revision"]
        or audit["model"] != stamp
        or audit["package"] != code["package"]
        or audit["script"] != digest(checks.SCRIPTS / "export_inspection_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_inspection_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different inspection sources, parameters or predictions")
    for case in p.CASES:
        for j in c.GROUPS:
            if digest(logits(folder, case, j)) != choices["runs"][case][0][j]["tensor"]:
                raise ValueError("Different archived readout")
    if single(folder, questions(folder), 0, "league", None, "observed") != read(
        folder / "example.json"
    ):
        raise ValueError("Changed inspection example")
    return stamp
