"""Check and query the public Support Players archive with CPU libraries alone."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from . import support_duel as api
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
NAME = "support-players"
DOCS = ("questions", "examples", "prompts", "fit", "picks")
KEYS = tuple(c.order(False)[1:])
ENTRIES = api.TEST * api.VIEWS
GROUPS = range(len(api.CONTEXTS))
PREDICTIONS = ENTRIES * len(c.order(False))


def files(reports):
    return {
        "README.md": Path("cards/support-players.md"),
        "rules-paired-supports.json": p.CONFIG,
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "support_package.py",
            "reader": checks.MODULES / "support_duel.py",
            "prompts": checks.MODULES / "support_prompts.py",
            "forecasts": Path("src/atompile/support_decisions.py"),
            "rules": Path("src/atompile/paired_supports.py"),
            "review": Path("src/atompile/support_policy.py"),
            "actions": Path("src/atompile/support_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "support_choices.py",
            "fit": checks.MODULES / "support_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown support adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def logits(folder, case, j):
    if case != "test" or type(j) is not int or j not in GROUPS:
        raise ValueError("Unknown readout block")
    return folder / "logits" / f"{case}-{j}.safetensors"


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.SUPPORT_PLAYERS:
        raise ValueError("Expected the Support Players model")
    return stamp


def questions(folder):
    q = read(folder / "support-questions.json")
    rows = q["panels"]["test"]
    if q["protocol"] != p.PIN or p.stamp(q["features"]) != p.SOURCE or len(rows) != api.TEST:
        raise ValueError("Wrong path bank or test groups")
    seen = set()
    for i, row in enumerate(rows):
        if (
            set(row) != {"id", "removed", "menu", "inputs"}
            or row["id"] != f"test-{i // 2:03d}-{i % 2}"
            or row["menu"] != rows[i ^ 1]["menu"]
            or p.HOLDOUT not in row["removed"]
            or tuple(row["removed"]) in seen
            or row["inputs"] != p.inputs(q["features"], row["removed"], row["menu"])
        ):
            raise ValueError("Wrong support example")
        seen.add(tuple(row["removed"]))
    return rows


def request(rows, i):
    if len(rows) != api.TEST:
        raise ValueError("Missing support inputs")
    row = rows[api.index(i)]
    return api.request({k: row[k] for k in api.FIELDS})


def scores(folder, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, "test", j))
    c.pack(values, api.CONTEXTS[j])
    return values


def single(folder, rows, index, policy, seed):
    request(rows, index)
    j, _ = api.location(index)
    values = api.choose(scores(folder, j), index, policy, seed)
    return dict(index=index, **api.describe(rows[index], policy, seed, values))


def recorded(folder, index=0, policy="league", seed=None, *, sha256=None):
    """Recover a paired decision from the released model without updating weights or using a GPU."""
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
            raise ValueError("Changed support projection")
        files[name] = (role, path, pin)
    if len({h for _, _, h in files.values()}) != len(KEYS):
        raise ValueError("Duplicate support adapter")
    return files


def binding(training, choices):
    prefixes = {}
    scores = {}
    for j, block in zip(GROUPS, choices["runs"][0], strict=True):
        if block["case"] != "test" or block["part"] != j:
            raise ValueError("Changed block order")
        key = f"test-{j}"
        prefixes[key] = block["prefix"]["sha256"]
        scores[key] = block["scores"]
    return dict(
        inputs=ENTRIES,
        predictions=PREDICTIONS,
        logits=PREDICTIONS * m.WIDTH,
        revision=training["plan"]["revision"],
        tokenizer=training["plan"]["tokenizer"],
        prefixes=prefixes,
        scores=scores,
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "support-repairs-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = read(folder / "support-fit.json")
    choices = read(folder / "support-choices.json")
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
        or audit["script"] != digest(checks.SCRIPTS / "export_support_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_support_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different support sources, parameters or predictions")
    for j in GROUPS:
        if digest(logits(folder, "test", j)) != choices["runs"][0][j]["tensor"]:
            raise ValueError("Different archived readout")
    if single(folder, questions(folder), 0, "league", None) != read(folder / "example.json"):
        raise ValueError("Changed support example")
    return stamp
