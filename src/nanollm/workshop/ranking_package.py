"""Export the 24 trained rankers and sector testers with a complete decision trace."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import integrity
from atompile import ranking_archive as t
from atompile.fetch import atomic_json, digest
from nanollm.gears.mount_report import compare_lock
from nanollm.posttrain import backbone, text

from . import ranking_archive as archive
from . import ranking_player as player
from . import role_io as io

p, c, v = player.run, player.c, archive.v
r, k, fit = p.r, p.k, p.fit
sh, peft_io = io.sh, io.peft_io
NAME = "ranking-players"
STAGE = Path("artifacts/experiments") / NAME
CARD = Path("cards/ranking-players.md")
EXPORT = Path("reports/ranking-players-export.json")
AUDIT = Path("reports/ranking-players-audit.json")


def sources():
    return {
        "README.md": CARD,
        "settings.json": k.SPEC,
        "shims.json": sh.shims.CONFIG,
        "hardware.json": sh.shims.study.SEAL,
        "menus.json": k.PLAN,
        "measurements.json": k.a.TRAIN,
        "training.json": k.FIT,
        "choices.json": k.DECISIONS,
        "evaluation.json": k.MEASURES,
        "results.json": k.REPORT,
    }


def directory(folder, view):
    if view not in c.rank.VIEWS:
        raise ValueError("Expected plain or ranked weights")
    return folder if view == "plain" else folder / "ranked"


def weights(folder, view, seed, role):
    return sh.weights(directory(folder, view), seed, role)


def adapters(training):
    return {
        view + "." + key: pin
        for view in c.rank.VIEWS
        for key, pin in sh.adapter_hashes(training["views"][view]).items()
    }


def architecture(training, manifest):
    meta = sh.architecture(training["views"]["plain"], manifest)
    paths = {
        view + "." + fit.name(seed, role): str(directory(Path("."), view) / path)
        for view in c.rank.VIEWS
        for seed, role, path in sh.options()
    }
    if set(paths) != set(adapters(training)):
        raise ValueError("Incomplete ranker layout")
    for view in c.rank.VIEWS:
        plan = training["views"][view]["run"]["prefix_plan"]
        if (
            plan["tokens"]["vocabulary"] != meta["tokens"]
            or plan["revision"] != meta["revision"]
            or plan["view"] != view
            or plan["microbatch"] != 6
            or plan["final_batch"] != 16
        ):
            raise ValueError("Changed ranking configuration")
    return meta | dict(
        protocol=k.PIN,
        menus=v.MENUS,
        paths=paths,
        primary="plain." + fit.name(r.seeds()[0], "league"),
        prompt_module=digest(Path(c.rank.__file__)),
        inference=digest(Path(player.__file__)),
        width=r.enc.WIDTH,
        pad_right=199999,
        inference_batch=1,
        training_batch=16,
        requests_per_menu=6,
        designer="One score per edit. Subtract B from A in float32. Sort the six displayed numerical tuples before batching and return the winning physical index.",
        tester="Average each digit over the six questions in float64, round once to float32 and subtract the corresponding frozen mean in float32.",
        baseline=p.original.tape.MODEL,
    )


def extras(training, choices):
    """Path at export, relative scratch path, expected digest."""
    for view in c.rank.VIEWS:
        run = training["views"][view]["run"]
        log = directory(Path("."), view) / "logits"
        yield log / "base.safetensors", Path(view) / "base.safetensors", run["base"]
        for seed in map(str, r.seeds()):
            for name in ("trace", "scores"):
                filename = name + ".safetensors"
                yield (
                    log / (seed + "-" + filename),
                    Path(view) / seed / filename,
                    run["seeds"][seed]["files"][filename],
                )
    for view in c.VIEWS:
        name = view + ".safetensors"
        yield Path("logits") / name, Path("predict") / name, choices["runs"][view]["scores"]


def observations(folder, choices):
    obs = k.read(folder / "observations.json")
    if (
        not isinstance(obs, list)
        or len(obs) != t.STAGES["test"]
        or k.q.fingerprint(obs) != choices["observations"]
    ):
        raise ValueError("Changed evaluation observations")
    for item in obs:
        c.rank.ordering(item)
    return obs


def logits(folder, view):
    if view not in c.VIEWS:
        raise ValueError("Unknown presentation")
    return {
        k: z.tolist()
        for k, z in fit.fit.reader(folder / "logits" / (view + ".safetensors")).items()
    }


def examples(folder, obs, choices):
    return {
        view: player.recorded(obs, choices, logits(folder, view), view, "league", r.seeds()[0])
        for view in c.rank.VIEWS
    }


def store(root, dest, training, choices, src):
    dest.mkdir()
    for name, path in src.items():
        shutil.copyfile(path, dest / name)
    for path, local, sha in extras(training, choices):
        if digest(root / local) != sha:
            raise ValueError("Different tensor record")
        (dest / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / local, dest / path)
    hashes = adapters(training)
    for view in c.rank.VIEWS:
        for seed, role, _ in sh.options():
            where = weights(dest, view, seed, role)
            where.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(root / view / str(seed) / (role + ".safetensors"), where)
            if digest(where) != hashes[view + "." + fit.name(seed, role)]:
                raise ValueError("Different adapter digest")
            atomic_json(where.parent / "adapter_config.json", peft_io.config())


def stored(folder, training, choices):
    ids = adapters(training)
    if len(ids) != 24 or len(set(ids.values())) != 24:
        raise ValueError("Missing or repeated adapter")
    for view in c.rank.VIEWS:
        for seed, role, _ in sh.options():
            path = weights(folder, view, seed, role).parent
            peft_io.read(path, ids[view + "." + fit.name(seed, role)])
    for path, _, sha in extras(training, choices):
        if digest(folder / path) != sha:
            raise ValueError("Changed scores or traces")


def verify(folder, sha256=None):
    record = (
        integrity.verify(folder, sha256=sha256)
        if sha256 is not None
        else integrity.verify(folder, index=Path("reports/experiments.json"))
    )
    if record.get("experiment") != integrity.RANKING_PLAYERS:
        raise ValueError("Expected a ranking package")
    if any(digest(folder / key) != digest(path) for key, path in sources().items()):
        raise ValueError("Unmatched report")
    data = k.read(archive.RECEIPT)
    training = p.sealed(digest(k.FIT))
    choices = k.read(k.DECISIONS)
    results = k.read(k.REPORT)
    obs = observations(folder, choices)
    stored(folder, training, choices)
    if (
        data["protocol"] != k.PIN
        or data["menus"] != r.MENUS
        or digest(k.PLAN) != r.MENUS
        or data["sources"] != {key: digest(path) for key, path in archive.sources().items()}
        or any(choices[name] != val for name, val in p.spec(obs, digest(k.FIT)).items())
        or any(
            results[name] != val
            for name, val in dict(
                protocol=k.PIN,
                menus=r.MENUS,
                choices=digest(k.DECISIONS),
                test=digest(k.MEASURES),
                fit=digest(k.FIT),
            ).items()
        )
        or k.read(folder / "architecture.json") != architecture(training, data["sha256"])
        or k.read(folder / "example.json") != examples(folder, obs, choices)
    ):
        raise ValueError("Different source or example")
    return record


def build(root, dest, seal, manifest, data):
    rows, training, choices, raw = v.sealed(seal)
    if k.read(archive.RECEIPT)["sha256"] != manifest:
        raise ValueError("Wrong dataset")
    db = t.evidence(data, sha256=manifest)
    observed = [c.game.observe(m) for m in t.games(db, "test")]
    if observed != [c.game.observe(m) for m in rows]:
        raise ValueError("Different menus")
    store(root, dest, training, choices, sources())
    if {view: logits(dest, view) for view in c.VIEWS} != raw:
        raise ValueError("Changed logit tensors")
    atomic_json(dest / "architecture.json", architecture(training, manifest))
    atomic_json(dest / "observations.json", observed)
    atomic_json(dest / "example.json", examples(dest, observed, choices))
    record = io.finish(dest, integrity.RANKING_PLAYERS)
    return dict(
        model=verify(dest, digest(record)),
        dataset=manifest,
        sources={key: digest(path) for key, path in sources().items()},
        adapters=adapters(training),
        package=digest(Path(__file__)),
        reader=digest(Path(player.__file__)),
        shared=digest(Path(sh.__file__)),
        fit=digest(Path(r.__file__)),
        analysis=digest(Path(t.results.__file__)),
    )


def unpack(folder, root, record, doc, obs):
    for path, local, _ in extras(record, doc):
        (root / local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / path, root / local)
    for view in c.rank.VIEWS:
        sub = root / view
        report = record["views"][view]
        run = report["run"]
        keys = ("protocol", "training", "menus", "games", "ordered_labels", "source", "prefix_plan")
        atomic_json(sub / "plan.json", {k: run[k] for k in keys})
        atomic_json(sub / "fit.json", run)
        atomic_json(sub / "audit.json", report)
        for seed, role, _ in sh.options():
            shutil.copyfile(
                weights(folder, view, seed, role), sub / str(seed) / (role + ".safetensors")
            )
        for seed, item in run["seeds"].items():
            atomic_json(sub / seed / "receipt.json", item)
    atomic_json(root / "predict" / "plan.json", p.spec(obs, doc["fit"]))
    for view, item in doc["runs"].items():
        atomic_json(p.paths(root / "predict", view)[0], item)


def recover(folder, root, data, manifest, ck, original):
    db = t.evidence(data, sha256=manifest)
    record, doc, results = [
        k.read(folder / (name + ".json")) for name in ("training", "choices", "results")
    ]
    obs = observations(folder, doc)
    unpack(folder, root, record, doc, obs)
    rows = list(t.games(db, "train"))
    train = p.p.Training(
        [c.game.observe(q) for q in rows], np.asarray([q["passed"] for q in rows], np.uint8)
    )
    compare_lock(record, r.summary(root, train, ck))
    test = list(t.games(db, "test"))
    if obs != [c.game.observe(q) for q in test]:
        raise ValueError("Changed questions")
    decisions, raw = p.proposals(root, original, ck, digest(k.FIT), obs, record)
    weights = t.read_coefficients(db, rows)
    current, readout = t.decisions(test, t.rows(db, "decisions", "test"), weights)
    if (
        raw != readout
        or decisions != doc
        or any(doc[u] != v for u, v in current.items())
        or any(record[u] != w for u, w in weights.items())
    ):
        raise ValueError("Different assessment")
    grades = t.results.grades(test, [q["stiffness_A2"] for q in test], weights, current, readout)
    for name, item in grades.items():
        compare_lock(results[name], item)
    return dict(
        dataset=manifest,
        examples=len(rows),
        menus=len(test),
        predictions=len(c.PLAYERS) * len(c.VIEWS) * len(test),
        decisions=t.COUNTS["decisions"]["test"],
        active_logits=sum(d["active_logits"] for d in current["views"].values()),
        choices=digest(k.DECISIONS),
        primary=results["primary"],
    )


def operators(folder, ck, skeleton):
    import peft
    import transformers

    base = backbone.checkpoint("gpt-oss", ck, weights=False)
    cfg = dict(local_files_only=True, trust_remote_code=False)
    config = transformers.AutoConfig.from_pretrained(base, **cfg)
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, **cfg)
    codec = text.Encoding("gpt-oss", ck)
    info = k.read(folder / "architecture.json")
    examples = k.read(folder / "example.json")
    hashes = adapters(k.read(folder / "training.json"))
    checks = {}
    prompts = {}
    for view in c.rank.VIEWS:
        tokens = []
        for prompt in examples[view]["prompts"]:
            msg = info["template"].format(prompt=prompt)
            ids = tokenizer.encode(msg, add_special_tokens=False)
            if (
                info["pad_right"] != codec.pad
                or ids != codec.prompt(prompt)
                or any(
                    tokenizer.encode(msg + w, add_special_tokens=False) != ids + [num]
                    for w, num in zip(info["words"], info["tokens"], strict=True)
                )
            ):
                raise ValueError("Tokenizer changed")
            tokens.append(ids)
        prompts[view] = k.q.fingerprint(tokens)
        for seed, role, _ in sh.options():
            name = view + "." + fit.name(seed, role)
            sub = weights(folder, view, seed, role).parent
            raw = peft_io.read(sub, hashes[name])
            loaded = peft_io.load_peft(skeleton(config), sub, raw)
            del loaded
            checks[name] = peft_io.operators(sub, raw)
    return dict(
        operators=checks,
        peft=peft.__version__,
        transformers=transformers.__version__,
        tokenizer=digest(base / "tokenizer.json"),
        prompts=prompts,
        loader=digest(Path(peft_io.__file__)),
        targets=digest(Path(io.peft_check.__file__)),
    )


def check(folder, sha256, data, ck, skeleton, original):
    stamp = verify(folder, sha256)
    info = k.read(folder / "architecture.json")
    ops = operators(folder, ck, skeleton)
    with TemporaryDirectory() as tmp:
        recovery = recover(folder, Path(tmp), data, info["dataset"], ck, original)
    return dict(model=stamp, recovery=recovery, package=digest(Path(__file__)), **ops)
