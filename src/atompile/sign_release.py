"""Check and query the public Sign Players archive with CPU libraries alone."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from . import sign_duel as api
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
NAME = "sign-players"
DOCS = ("examples", "prompts", "fit", "predictions")
KEYS = tuple(c.order(False)[1:])
ENTRIES = p.SIZE
PREDICTIONS = ENTRIES * len(c.order(False)) * p.COLS


def files(reports):
    return {
        "README.md": Path("cards/sign-players.md"),
        "rules-eight-signs.json": p.CFG,
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "sign_package.py",
            "reader": checks.MODULES / "sign_duel.py",
            "prompts": checks.MODULES / "sign_prompts.py",
            "forecasts": Path("src/atompile/sign_choices.py"),
            "rules": Path("src/atompile/sign_models.py"),
            "review": Path("src/atompile/sign_review.py"),
            "actions": Path("src/atompile/sign_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "sign_players.py",
            "fit": checks.MODULES / "sign_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown sign adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def logits(folder, case, j):
    if case != "test" or type(j) is not int or j not in c.GROUPS:
        raise ValueError("Unknown readout block")
    return folder / "logits" / f"{case}-{j}.safetensors"


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.SIGN_PLAYERS:
        raise ValueError("Expected the Sign Players model")
    return stamp


def questions(folder):
    board = read(folder / "sign-examples.json")
    rows = board["evaluation"]
    if (
        board["protocol"] != p.PIN
        or board["labels"] != list(p.LABELS)
        or len(rows) != p.TEST
        or any(set(q) != {"name", "group", "carbon_sha256", "inputs"} for q in rows)
        or len({q["name"] for q in rows}) != p.TEST
        or len({q["carbon_sha256"] for q in rows}) != p.TEST
        or [q["name"] for q in rows] != sorted(q["name"] for q in rows)
    ):
        raise ValueError("Different forecast subjects")
    for item in rows:
        api.question(item["inputs"])
    return rows


def request(rows, i):
    if len(rows) != p.TEST:
        raise ValueError("Missing forecast inputs")
    return api.question(rows[api.index(i)]["inputs"])


def scores(folder, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, "test", j))
    c.pack(values, j)
    return values


def single(folder, rows, index, policy, seed):
    req = request(rows, index)
    j, _ = api.location(index)
    values = api.choose(scores(folder, j), index, policy, seed)
    return dict(index=index, **api.describe(req, policy, seed, values))


def recorded(folder, index=0, policy="league", seed=None, *, sha256=None):
    """Recover a forecast from the released model without updating weights or using a GPU."""
    api.required(policy, seed)
    record = receipt(folder, sha256)
    return dict(model=record["sha256"], **single(folder, questions(folder), index, policy, seed))


def paths(folder, training):
    files = {}
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = weights(folder, name)
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed sign projection")
        files[name] = (role, path, pin)
    if len({h for _, _, h in files.values()}) != len(KEYS):
        raise ValueError("Duplicate sign adapter")
    return files


def binding(training, choices):
    prefixes = {}
    scores = {}
    for j, block in zip(c.GROUPS, choices["runs"][0], strict=True):
        if block["case"] != "test" or block["part"] != j:
            raise ValueError("Changed block order")
        key = f"test-{j}"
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
    data = read(reports / "balanced-cuts-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = read(folder / "sign-fit.json")
    choices = read(folder / "sign-predictions.json")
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
        or audit["script"] != digest(checks.SCRIPTS / "export_sign_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_sign_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different sign sources, parameters or predictions")
    for j in c.GROUPS:
        if digest(logits(folder, "test", j)) != choices["runs"][0][j]["tensor"]:
            raise ValueError("Different archived readout")
    if single(folder, questions(folder), 0, "league", None) != read(folder / "example.json"):
        raise ValueError("Changed sign example")
    return stamp
