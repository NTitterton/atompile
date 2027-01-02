"""Restore the independent players across four presentations on CPU."""

from __future__ import annotations

from pathlib import Path

from . import integrity
from . import pattern_releases as checks
from . import separate_duel as api
from .fetch import digest

read = checks.read
m, p, c = api.m, api.p, api.c
r, d = api.r, api.d
NAME = "separate-players"
DOCS = ("plan", "parent", "fit", "questions", "inputs")
KEYS = api.KEYS
GROUPS = tuple(range(c.BLOCKS))
PREDICTIONS = r.M * len(r.VIEWS) * len(c.PLAYERS)


ADDITIONS = ("separate-tokens", "separate-probe", "separate-fit", "separate-choices")


def files(reports):
    return {
        "README.md": Path("cards/separate-players.md"),
        "rules-brake-players.json": p.CFG,
        "rules-five-brake-design.json": d.CFG,
        "rules-shuffled-cuts.json": r.original.CFG,
        "rules-separate-cuts.json": r.CFG,
        **{k + ".json": reports / (k + ".json") for k in ADDITIONS},
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
        **{m.PLANS[k] + ".json": reports / (m.PLANS[k] + ".json") for k in DOCS},
    }


def shared(pins):
    """Cut Permutations supplies the practice games and the ordinary shuffled run."""
    extra = {"README.md", "rules-separate-cuts.json", *(k + ".json" for k in ADDITIONS)}
    return {k: v for k, v in pins.items() if k not in extra}


def implementation():
    return checks.pins(
        {
            "package": checks.MODULES / "separate_package.py",
            "reader": checks.MODULES / "separate_duel.py",
            "prompts": checks.MODULES / "brake_tokens.py",
            "forecasts": Path("src/atompile/brake_choices.py"),
            "rules": Path("src/atompile/brake_design.py"),
            "review": Path("src/atompile/brake_players.py"),
            "mapping": checks.MODULES / "separate_cuts.py",
            "rankings": Path("src/atompile/separate_choices.py"),
            "trainer": checks.MODULES / "separate_fit.py",
            "groups": checks.MODULES / "paired_queries.py",
            "contexts": Path("src/atompile/paired_queries.py"),
            "games": Path("src/atompile/separate_cuts.py"),
            "prediction": checks.MODULES / "separate_choices.py",
            "live": checks.MODULES / "brake_duel.py",
            "source": Path("src/atompile/brake_duel.py"),
            "reference": checks.MODULES / "permutation_duel.py",
            "baseline": Path("src/atompile/shuffled_cuts.py"),
            "reference_fit": checks.MODULES / "shuffled_fit.py",
            "permutations": checks.MODULES / "shuffled_cuts.py",
            "drawings": Path("src/atompile/cut_permutations.py"),
            "actions": Path("src/atompile/separate_duel.py"),
            "release": Path(__file__),
            "shared": checks.MODULES / "role_io.py",
            "players": checks.MODULES / "brake_players.py",
            "fit": checks.MODULES / "brake_fit.py",
            "loader": checks.MODULES / "drive_package.py",
        }
    )


def weights(folder, name):
    if name not in KEYS:
        raise ValueError("Unknown separate player")
    return folder.joinpath(*name.split("-"), "adapter_model.safetensors")


def receipt(folder, sha256=None):
    params = (
        {"sha256": sha256} if sha256 is not None else {"index": Path("reports/experiments.json")}
    )
    stamp = integrity.verify(folder, **params)
    if stamp.get("experiment") != integrity.SEPARATE_PLAYERS:
        raise ValueError("Expected the Separate Players model")
    return stamp


def snapshots(folder):
    return read(folder / "separate-fit.json")


def references(training):
    return c.expected(training)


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
    test = read(folder / "shuffled-cuts.json")["drawings"]
    d.names(previous, "train")
    r.original.r.words(test, r.M)
    return {"train": previous, "test": test}


def logits(folder, index):
    if type(index) is not int or index not in GROUPS:
        raise ValueError("Unknown group")
    return folder / "logits" / f"test-{index}.safetensors"


def scores(folder, j):
    from safetensors.numpy import load_file

    values = load_file(logits(folder, j))
    packed = c.paired.pack(values, c.PLAYERS, c.SIZE)
    votes = read(folder / "separate-choices.json")
    for phase in ("forward", "reverse"):
        if d.stamp(packed) != votes["checks"][phase][str(j)]["scores"]:
            raise ValueError("Stored readouts differ from the filed scores")
    return values


def measured(folder):
    votes = read(folder / "separate-choices.json")
    ticket = read(folder / "separate-tokens.json")
    groups = [ticket["groups"]["test"][str(i)] for i in GROUPS]
    raw = {str(j): c.paired.pack(scores(folder, j), c.PLAYERS, c.SIZE) for j in GROUPS}
    x = c.paired.verify(votes["job"], groups, c.PLAYERS, raw, votes["checks"])
    if c.decide(x) != (votes["choices"], votes["reversal"]) or votes["readouts"] != c.READOUTS:
        raise ValueError("Different physical choices")
    return x


def decision(folder, i=0, policy="league", seed=None, *, role="designer", view="shuffled"):
    names = api.required(policy, seed, role)
    j, block, ix = api.group(i, view)
    matrix = scores(folder, j)
    word = drawings(folder)["test"][i]
    result = api.choose(
        word, policy, seed, {k: matrix[k][block][ix] for k in names}, role, view=view, i=i
    )
    api.check(result, read(folder / "separate-choices.json"), i)
    return dict(id=m.ident("test", i), players=list(names), **result)


def recorded(
    folder, i=0, policy="league", seed=None, *, role="designer", view="shuffled", sha256=None
):
    stamp = receipt(folder, sha256)
    return dict(model=stamp["sha256"], **decision(folder, i, policy, seed, role=role, view=view))


def binding(training, choices):
    if choices["job"]["weights"] != references(training):
        raise ValueError("Different adapter roster")
    blocks = choices["checks"]["forward"]
    return dict(
        inputs=r.M * len(r.VIEWS),
        predictions=PREDICTIONS,
        logits=PREDICTIONS * 32,
        revision=training["plan"]["revision"],
        tokenizer=training["plan"]["tokenizer"],
        prefixes={str(j): blocks[str(j)]["prefix"]["sha256"] for j in GROUPS},
        scores={str(j): blocks[str(j)]["scores"] for j in GROUPS},
    )


def adapter(folder, reports):
    """Rebuild the public directory entry from the immutable release receipts."""
    data = read(reports / "cut-permutations-dataset.json")
    exported = read(reports / (NAME + "-export.json"))
    audit = read(reports / (NAME + "-audit.json"))
    replay = read(reports / (NAME + "-replay.json"))
    code = implementation()
    sources = checks.pins(files(reports))
    stamp = receipt(folder, exported["model"]["sha256"])
    training = snapshots(folder)
    choices = read(folder / "separate-choices.json")
    hashes = {k: h for k, (_, _, h) in paths(folder, training).items()}
    meta = read(folder / "architecture.json")
    expected = binding(training, choices)
    if (
        not checks.same(folder, sources)
        or any(data["sources"][k] != v for k, v in shared(sources).items())
        or exported
        != dict(model=stamp, dataset=data["sha256"], sources=sources, adapters=hashes, **code)
        or meta["dataset"] != data["sha256"]
        or meta["revision"] != training["plan"]["revision"]
        or audit["model"] != stamp
        or audit["package"] != code["package"]
        or audit["script"] != digest(checks.SCRIPTS / "export_separate_players.py")
        or audit["probe"] != digest(checks.SCRIPTS / "hf_probe.py")
        or set(audit["operators"]) != set(KEYS)
        or audit["recovery"] != expected
        or replay
        != dict(
            **expected,
            model=stamp["sha256"],
            script=digest(checks.SCRIPTS / "replay_separate_players.py"),
            package=code["package"],
        )
    ):
        raise ValueError("Different isolated marker sources, parameters or predictions")
    measured(folder)
    if decision(folder) != read(folder / "example.json"):
        raise ValueError("Changed stored example")
    return stamp
