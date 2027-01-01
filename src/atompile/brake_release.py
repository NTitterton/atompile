"""Check and query the public Brake Players archive with CPU libraries alone."""

from __future__ import annotations

from pathlib import Path

from . import brake_duel as api
from . import integrity
from . import pattern_releases as checks
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
NAME = "brake-players"
DOCS = ("plan", "tasks", "tokens", "fit", "votes")
KEYS = tuple(p.names()[1:])
ENTRIES = sum(p.d.SIZES.values())
GROUPS = c.ALL
PREDICTIONS = ENTRIES * len(p.names())


def files(reports):
    return {
        "README.md": Path("cards/brake-players.md"),
        "rules-brake-players.json": p.CFG,
        "rules-five-brake-design.json": p.d.CFG,
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "brake_package.py",
            "reader": checks.MODULES / "brake_duel.py",
            "prompts": checks.MODULES / "brake_tokens.py",
            "forecasts": Path("src/atompile/brake_choices.py"),
            "rules": Path("src/atompile/brake_design.py"),
            "review": Path("src/atompile/brake_players.py"),
            "rankings": Path("src/atompile/brake_tasks.py"),
            "drawings": Path("src/atompile/five_brakes.py"),
            "actions": Path("src/atompile/brake_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "brake_players.py",
            "fit": checks.MODULES / "brake_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown brake adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def logits(folder, case, j):
    return folder / "logits" / (c.key(case, j) + ".safetensors")


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.BRAKE_PLAYERS:
        raise ValueError("Expected the Brake Players model")
    return stamp


def drawings(folder):
    plan = read(folder / "brake-drawings.json")
    if plan["protocol"] != p.d.PIN or set(plan["drafts"]) != set(p.PARTS):
        raise ValueError("Unexpected drawing protocol or panel names")
    return plan["drafts"]


def scores(folder, case, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, case, j))
    c.pack(values, case, j)
    return values


def measured(folder):
    choices = read(folder / "brake-players.json")
    raw = {}
    for (case, j), row in zip(GROUPS, choices["runs"][0], strict=True):
        if digest(logits(folder, case, j)) != row["tensor"]:
            raise ValueError("Changed saved scores")
        raw[c.key(case, j)] = c.pack(scores(folder, case, j), case, j)
    history = c.validate_runs(
        choices["job"],
        choices["runs"],
        raw,
        read(folder / "brake-tokens.json"),
        read(folder / "brake-fit.json"),
    )
    if history != choices["historical"]:
        raise ValueError("Training game logits differ")
    return raw


def decision(folder, split="test", i=0, policy="league", seed=None):
    names = api.required(policy, seed)
    j, block, within = api.group(split, i)
    choices = read(folder / "brake-players.json")
    index = c.ALL.index((split, j))
    expected = choices["runs"][0][index]
    if (
        expected["case"] != split
        or expected["part"] != j
        or digest(logits(folder, split, j)) != expected["tensor"]
    ):
        raise ValueError("Different logits or group")
    values = scores(folder, split, j)
    word = drawings(folder)[split][i]
    out = api.choose(word, policy, seed, {k: values[k][block][within] for k in names})
    api.check(out, choices, split, i)
    return dict(id=m.prompt.ident(split, i), **out)


def recorded(folder, split="test", i=0, policy="league", seed=None, *, sha256=None):
    stamp = receipt(folder, sha256)
    return dict(model=stamp["sha256"], **decision(folder, split, i, policy, seed))


def paths(folder, training):
    files = {}
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = weights(folder, name)
        pin = training["run"]["seeds"][str(seed)][phase]["adapters"][role]
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed brake projection")
        files[name] = (role, path, pin)
    if len({h for _, _, h in files.values()}) != len(KEYS):
        raise ValueError("Duplicate brake adapter")
    return files


def binding(training, choices):
    prefixes = {}
    table = {}
    for (split, j), block in zip(GROUPS, choices["runs"][0], strict=True):
        if block["case"] != split or block["part"] != j:
            raise ValueError("Changed prompt block order")
        key = c.key(split, j)
        prefixes[key] = block["prefix"]["sha256"]
        table[key] = block["scores"]
    return dict(
        inputs=ENTRIES,
        predictions=PREDICTIONS,
        logits=PREDICTIONS * 32,
        revision=training["plan"]["revision"],
        tokenizer=training["plan"]["tokenizer"],
        prefixes=prefixes,
        scores=table,
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "five-brakes-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = read(folder / "brake-fit.json")
    choices = read(folder / "brake-players.json")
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
        or audit["script"] != digest(checks.SCRIPTS / "export_brake_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_brake_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different brake sources, parameters or predictions")
    for index, (case, j) in enumerate(GROUPS):
        if digest(logits(folder, case, j)) != choices["runs"][0][index]["tensor"]:
            raise ValueError("Different archived readout")
    if decision(folder) != read(folder / "example.json"):
        raise ValueError("Changed brake example")
    return stamp
