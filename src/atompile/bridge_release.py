"""Check and query the public Bridge Players archive with CPU libraries alone."""

from __future__ import annotations

from pathlib import Path

from . import bridge_duel as api
from . import integrity
from . import pattern_releases as checks
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
NAME = "bridge-players"
DOCS = ("pairs", "study", "tokens", "fit", "logits")
KEYS = tuple(c.order(False)[1:])
ENTRIES = p.CONTEXTS
GROUPS = range(len(c.SIZES))
PREDICTIONS = ENTRIES * len(c.order(False))


def files(reports):
    return {
        "README.md": Path("cards/bridge-players.md"),
        "rules-bridge-game.json": p.CONFIG,
        "rules-two-bridges.json": p.tb.CONFIG,
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "bridge_package.py",
            "reader": checks.MODULES / "bridge_duel.py",
            "prompts": checks.MODULES / "bridge_prompts.py",
            "forecasts": Path("src/atompile/bridge_choices.py"),
            "rules": Path("src/atompile/two_bridges.py"),
            "review": Path("src/atompile/bridge_game.py"),
            "rankings": Path("src/atompile/bridge_search.py"),
            "drawings": Path("src/atompile/bridge_drawings.py"),
            "actions": Path("src/atompile/bridge_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "bridge_choices.py",
            "fit": checks.MODULES / "bridge_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown bridge adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def logits(folder, case, j):
    if case != "pairs" or type(j) is not int or j not in GROUPS:
        raise ValueError("Unknown readout block")
    return folder / "logits" / f"{case}-{j}.safetensors"


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.BRIDGE_PLAYERS:
        raise ValueError("Expected the Bridge Players model")
    return stamp


def note(folder):
    file = folder / "bridge-interactions.json"
    tokens = read(folder / "bridge-tokens.json")
    study = read(folder / "bridge-game.json")
    pin = tokens["interactions"]
    pair = p.tb.read(file, pin, p.tb.LIMIT)
    if (
        study["interactions"] != pin
        or study["protocol"] != p.PIN
        or tokens["protocol"] != p.PIN
        or pair["protocol"] != p.tb.PIN
        or p.tb.stamp(pair["features"]) != p.tb.SOURCE
        or p.tb.stamp(m.prompts(pair)) != tokens["prompts"]
        or p.tb.expansion(pair["features"], pair["inputs"])
        != (pair["terms"], pair["missing_terms"])
    ):
        raise ValueError("Changed interaction basis")
    return pair


def measured(folder):
    choices = read(folder / "bridge-players.json")
    blocks = {}
    for j in GROUPS:
        if digest(logits(folder, "pairs", j)) != choices["runs"][0][j]["tensor"]:
            raise ValueError("Different readout group")
        blocks[str(j)] = c.pack(scores(folder, j), c.SIZES[j])
    c.validate_runs(
        choices["job"],
        choices["runs"],
        blocks,
        read(folder / "bridge-fit.json"),
        read(folder / "bridge-tokens.json"),
    )
    return blocks


def decision(folder, menu=None, policy="league", seed=None):
    pairs = note(folder)
    if menu is None:
        menu = api.example(pairs)
    return api.recorded(pairs, menu, policy, seed, c.unpack(measured(folder)))


def recorded(folder, menu=None, policy="league", seed=None, *, sha256=None):
    """Verify the archive before using any stored pair predictions."""
    result = receipt(folder, sha256)
    return dict(model=result["sha256"], **decision(folder, menu, policy, seed))


def scores(folder, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, "pairs", j))
    c.pack(values, c.SIZES[j])
    return values


def paths(folder, training):
    files = {}
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = weights(folder, name)
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed bridge projection")
        files[name] = (role, path, pin)
    if len({h for _, _, h in files.values()}) != len(KEYS):
        raise ValueError("Duplicate bridge adapter")
    return files


def binding(training, choices):
    prefixes = {}
    scores = {}
    for j, block in zip(GROUPS, choices["runs"][0], strict=True):
        if block["case"] != "pairs" or block["part"] != j:
            raise ValueError("Changed block order")
        key = f"pairs-{j}"
        prefixes[key] = block["prefix"]["sha256"]
        scores[key] = block["scores"]
    return dict(
        inputs=ENTRIES,
        predictions=PREDICTIONS,
        logits=PREDICTIONS * p.WIDTH,
        revision=training["plan"]["revision"],
        tokenizer=training["plan"]["tokenizer"],
        prefixes=prefixes,
        scores=scores,
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "bridge-search-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = read(folder / "bridge-fit.json")
    choices = read(folder / "bridge-players.json")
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
        or audit["script"] != digest(checks.SCRIPTS / "export_bridge_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_bridge_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different bridge sources, parameters or predictions")
    for j in GROUPS:
        if digest(logits(folder, "pairs", j)) != choices["runs"][0][j]["tensor"]:
            raise ValueError("Different archived readout")
    if decision(folder) != read(folder / "example.json"):
        raise ValueError("Changed bridge example")
    return stamp
