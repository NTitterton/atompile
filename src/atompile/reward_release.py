"""Verify every released reward adapter and recover the filed designer scores on CPU."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from . import reward_duel as api
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
r, d = m.r, m.d
NAME = "reward-players"
DOCS = ("plan", "parent", "fit", "questions", "inputs", "answers")
KEYS = api.KEYS
GROUPS = (0, 1)
PREDICTIONS = r.M * len(c.PLAYERS)


def files(reports):
    return {
        "README.md": Path("cards/reward-players.md"),
        "rules-brake-players.json": p.CFG,
        "rules-five-brake-design.json": d.CFG,
        "rules-reward-steps.json": r.CFG,
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "reward_package.py",
            "reader": checks.MODULES / "reward_duel.py",
            "prompts": checks.MODULES / "brake_tokens.py",
            "forecasts": Path("src/atompile/brake_choices.py"),
            "rules": Path("src/atompile/brake_design.py"),
            "review": Path("src/atompile/brake_players.py"),
            "rankings": Path("src/atompile/reward_choices.py"),
            "continuation": checks.MODULES / "reward_fit.py",
            "groups": checks.MODULES / "paired_queries.py",
            "contexts": Path("src/atompile/paired_queries.py"),
            "games": Path("src/atompile/reward_steps.py"),
            "prediction": checks.MODULES / "reward_choices.py",
            "live": checks.MODULES / "brake_duel.py",
            "source": Path("src/atompile/brake_duel.py"),
            "drawings": Path("src/atompile/reward_pairs.py"),
            "actions": Path("src/atompile/reward_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "brake_players.py",
            "fit": checks.MODULES / "brake_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown reward adapter")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.REWARD_PLAYERS:
        raise ValueError("Expected the Reward Players model")
    return stamp


def snapshots(folder):
    return read(folder / "brake-fit.json"), read(folder / "reward-fit.json")


def references(training):
    previous, updated = training
    pins = {}
    for key in KEYS:
        role, branch, seed = key.split("-")
        item = updated if branch in r.LAYERS else previous
        pins[key] = item["run"]["seeds"][seed][branch]["adapters"][role]
    if len(set(pins.values())) != 30 or not all(map(d.fingerprint, pins.values())):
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


def logits(folder, index):
    if type(index) is not int or index not in GROUPS:
        raise ValueError("Unknown group")
    return folder / "logits" / f"test-{index}.safetensors"


def scores(folder, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, j))
    packed = c.paired.pack(values, c.PLAYERS, p.PARTS["test"][j])
    votes = read(folder / "reward-choices.json")
    for phase in ("forward", "reverse"):
        if d.stamp(packed) != votes["checks"][phase][str(j)]["scores"]:
            raise ValueError("Stored readouts differ from the filed scores")
    return values


def measured(folder):
    votes = read(folder / "reward-choices.json")
    ticket = read(folder / "reward-tokens.json")
    raw = {str(j): c.paired.pack(scores(folder, j), c.PLAYERS, p.PARTS["test"][j]) for j in GROUPS}
    x = c.paired.verify(votes["job"], ticket["groups"], c.PLAYERS, raw, votes["checks"])
    probs, agreed = c.decisions(x)
    if (
        probs != votes["policies"]
        or agreed != votes["agreements"]
        or any(
            [d.ACTIONS[c.decoder.winner(row)] for row in values] != votes["choices"][key]
            for key, values in probs.items()
        )
    ):
        raise ValueError("Different reward votes")
    return x


def decision(folder, i=0, policy="fine_league", seed=None):
    names = api.required(policy, seed)
    j, block, ix = api.group(i)
    matrix = scores(folder, j)
    word = drawings(folder)["test"][i]
    result = api.choose(word, policy, seed, {k: matrix[k][block][ix] for k in names})
    api.check(result, read(folder / "reward-choices.json"), i)
    return dict(id=m.ident("test", i), players=list(names), **result)


def recorded(folder, i=0, policy="fine_league", seed=None, *, sha256=None):
    stamp = receipt(folder, sha256)
    return dict(model=stamp["sha256"], **decision(folder, i, policy, seed))


def binding(training, choices):
    previous, current = training
    if choices["job"]["weights"] != c.members(previous, current):
        raise ValueError("Different designer roster")
    blocks = choices["checks"]["forward"]
    return dict(
        inputs=r.M,
        predictions=PREDICTIONS,
        logits=PREDICTIONS * 32,
        revision=previous["plan"]["revision"],
        tokenizer=previous["plan"]["tokenizer"],
        prefixes={str(j): blocks[str(j)]["prefix"]["sha256"] for j in GROUPS},
        scores={str(j): blocks[str(j)]["scores"] for j in GROUPS},
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "reward-pairs-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = snapshots(folder)
    choices = read(folder / "reward-choices.json")
    hashes = {k: h for k, (_, _, h) in paths(folder, training).items()}
    meta = read(folder / "architecture.json")
    expected = binding(training, choices)
    if (
        not checks.same(folder, sources)
        or any(data["sources"][k] != v for k, v in sources.items() if k != "README.md")
        or exported
        != dict(model=stamp, dataset=data["sha256"], sources=sources, adapters=hashes, **code)
        or meta["dataset"] != data["sha256"]
        or meta["revision"] != training[0]["plan"]["revision"]
        or audit["model"] != stamp
        or audit["package"] != code["package"]
        or audit["script"] != digest(checks.SCRIPTS / "export_reward_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_reward_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different paired reward sources, parameters or predictions")
    measured(folder)
    if decision(folder) != read(folder / "example.json"):
        raise ValueError("Changed paired example")
    return stamp
