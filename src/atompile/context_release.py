"""Verify all released context adapters and recover the filed designer scores on CPU."""

from __future__ import annotations

from pathlib import Path

from . import context_duel as api
from . import integrity
from . import pattern_releases as checks
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
r, d = m.r, m.d
NAME = "context-players"
DOCS = ("plan", "questions", "tokens", "paired", "votes")
KEYS = api.KEYS
GROUPS = (0, 1)
VIEWS = m.VIEWS
o = m.o
PREDICTIONS = 2 * r.M * len(c.PLAYERS)


def files(reports):
    return {
        "README.md": Path("cards/context-players.md"),
        "rules-brake-players.json": p.CFG,
        "rules-five-brake-design.json": d.CFG,
        "rules-outer-pairs.json": o.CFG,
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "context_package.py",
            "reader": checks.MODULES / "context_duel.py",
            "prompts": checks.MODULES / "outer_pairs.py",
            "outer": Path("src/atompile/outer_pairs.py"),
            "forecasts": Path("src/atompile/brake_choices.py"),
            "rules": Path("src/atompile/brake_design.py"),
            "review": Path("src/atompile/brake_players.py"),
            "rankings": Path("src/atompile/outer_choices.py"),
            "training": checks.MODULES / "outer_training.py",
            "groups": checks.MODULES / "paired_queries.py",
            "contexts": Path("src/atompile/paired_queries.py"),
            "games": Path("src/atompile/reward_steps.py"),
            "prediction": checks.MODULES / "outer_choices.py",
            "live": checks.MODULES / "brake_duel.py",
            "source": Path("src/atompile/brake_duel.py"),
            "drawings": Path("src/atompile/cut_contexts.py"),
            "actions": Path("src/atompile/context_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "brake_players.py",
            "fit": checks.MODULES / "brake_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown context adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.CONTEXT_PLAYERS:
        raise ValueError("Expected the Context Players model")
    return stamp


def snapshots(folder):
    return read(folder / "outer-training.json")["views"]


def references(training):
    if set(training) != set(VIEWS):
        raise ValueError("Missing one training view")
    pins = {}
    for key in KEYS:
        role, stage, seed, view = key.split("-")
        pins[key] = training[view]["run"]["seeds"][seed][stage]["adapters"][role]
    if len(set(pins.values())) != 36 or not all(map(d.fingerprint, pins.values())):
        raise ValueError("Missing or repeated projections")
    return pins


def paths(folder, training):
    out = {}
    for key, pin in references(training).items():
        path = weights(folder, key)
        if path.is_symlink() or path.parent.is_symlink() or digest(path) != pin:
            raise ValueError("Changed projection")
        out[key] = (key.split("-")[0], path, pin)
    return out


def drawings(folder):
    previous = read(folder / "brake-drawings.json")["drafts"]["train"]
    test = read(folder / "reward-questions.json")["drawings"]
    d.names(previous, "train")
    r.words(test, r.M)
    return {"train": previous, "test": test}


def selected(files, view):
    if view not in VIEWS or set(files) != set(KEYS):
        raise ValueError("Expected both teams")
    return {k.rsplit("-", 1)[0]: v for k, v in files.items() if k.endswith("-" + view)}


def logits(folder, view, index):
    if view not in VIEWS or type(index) is not int or index not in GROUPS:
        raise ValueError("Unknown test group or view")
    return folder / "logits" / f"test-{view}-{index}.safetensors"


def scores(folder, view, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, view, j))
    packed = c.paired.pack(values, c.PLAYERS, p.PARTS["test"][j])
    votes = read(folder / "outer-choices.json")
    for phase in ("forward", "reverse"):
        if d.stamp(packed) != votes["checks"][view][phase][str(j)]["scores"]:
            raise ValueError("Stored scores differ from the chosen view")
    return values


def measured(folder):
    votes = read(folder / "outer-choices.json")
    ticket = read(folder / "outer-inputs.json")
    forms = drawings(folder)
    all_values = {}
    for view in VIEWS:
        raw = {
            str(j): c.paired.pack(scores(folder, view, j), c.PLAYERS, p.PARTS["test"][j])
            for j in GROUPS
        }
        groups = c.inputs(ticket, view, forms["test"])
        x = c.paired.verify(votes["jobs"][view], groups, c.PLAYERS, raw, votes["checks"][view])
        dist, agreement = c.decisions(x)
        for stage, rows in dist.items():
            label = view + "_" + stage
            codes = [d.ACTIONS[c.decoder.winner(row)] for row in rows]
            if (
                rows != votes["policies"][label]
                or agreement[stage] != votes["unanimous"][label]
                or codes != votes["choices"][label]
            ):
                raise ValueError("Different recorded votes")
        all_values[view] = x
    return all_values


def decision(folder, i=0, policy="league", seed=None, *, view="visible"):
    names = api.required(policy, seed)
    j, block, ix = api.group(i)
    matrix = scores(folder, view, j)
    word = drawings(folder)["test"][i]
    result = api.choose(word, policy, seed, {k: matrix[k][block][ix] for k in names}, view=view)
    api.check(result, read(folder / "outer-choices.json"), i)
    return dict(id=m.ident("test", i), players=list(names), **result)


def recorded(folder, i=0, policy="league", seed=None, *, view="visible", sha256=None):
    stamp = receipt(folder, sha256)
    return dict(model=stamp["sha256"], **decision(folder, i, policy, seed, view=view))


def binding(training, choices):
    if any(choices["jobs"][v]["weights"] != c.members(training[v]) for v in VIEWS):
        raise ValueError("Incorrect roster for the two views")
    plan = training["masked"]["plan"]
    if plan | dict(view="visible") != training["visible"]["plan"]:
        raise ValueError("Expected identical settings apart from the view")
    forward = {v: choices["checks"][v]["forward"] for v in VIEWS}
    return dict(
        inputs=2 * r.M,
        predictions=PREDICTIONS,
        logits=PREDICTIONS * 32,
        revision=plan["revision"],
        tokenizer=plan["tokenizer"],
        prefixes={
            v: {str(j): forward[v][str(j)]["prefix"]["sha256"] for j in GROUPS} for v in VIEWS
        },
        scores={v: {str(j): forward[v][str(j)]["scores"] for j in GROUPS} for v in VIEWS},
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "cut-contexts-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = snapshots(folder)
    choices = read(folder / "outer-choices.json")
    hashes = {k: h for k, (_, _, h) in paths(folder, training).items()}
    meta = read(folder / "architecture.json")
    expected = binding(training, choices)
    if (
        not checks.same(folder, sources)
        or any(data["sources"][k] != v for k, v in sources.items() if k != "README.md")
        or exported
        != dict(model=stamp, dataset=data["sha256"], sources=sources, adapters=hashes, **code)
        or meta["dataset"] != data["sha256"]
        or meta["revision"] != training["visible"]["plan"]["revision"]
        or audit["model"] != stamp
        or audit["package"] != code["package"]
        or audit["script"] != digest(checks.SCRIPTS / "export_context_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_context_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different context sources, parameters or predictions")
    measured(folder)
    if decision(folder) != read(folder / "example.json"):
        raise ValueError("Changed paired example")
    return stamp
