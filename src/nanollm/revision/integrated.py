"""Measure whether to spend the next three simulator calls on placement or tooth edits."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from atompile.fetch import digest
from nanollm import replay
from nanollm.gears import installed, retrofit, retrofit_policy, transfer
from nanollm.gears import retrofit_study as lab
from nanollm.posttrain.arena import GEAR_ACTIONS

from . import outcomes, pipeline, questions

CONFIG = Path("configs/integrated.json")
ROOT = Path("runs/integrated")
REPORT = Path("reports/integrated.json")
POLICIES = ("revision", "extra_mounts", "uniform", "shuffled", "integrated")


def parent():
    """Require the sealed policy and the original, hash-ordered evaluation subset."""
    cfg = outcomes.cycle_config(questions.settings())
    sha = digest(outcomes.CYCLES / "recipe.json")
    plan = transfer.read_plan(outcomes.CYCLES, cfg, sha)
    source = transfer.read(questions.QUESTIONS / "test.json")
    lock = questions.ROOT / "locked.json"
    choices = transfer.read(outcomes.TEST / "scored.json")
    by_id = {r["id"]: r["results"][plan["selection"]["recommended"]] for r in choices}
    if (
        plan["selection"] != transfer.read(lock)
        or source["lock"] != digest(lock)
        or plan["revision"] != digest(outcomes.TEST / "result.json")
        or plan["test"] != digest(outcomes.TEST / "scored.json")
        or plan["briefs"] != source["sha256"]
        or source["cycles"] != [dict(id=row["id"], order=row["slot"]) for row in plan["requests"]]
        or len(by_id) != 576
    ):
        raise ValueError("Changed feedback policy or input subset")
    for row in plan["requests"]:
        base = by_id[row["id"]]
        if row["sequences"]["recommended"] != base["actions"] or any(
            base[k] != v for k, v in row["selected"]["recommended"].items()
        ):
            raise ValueError("Changed sequence or installation")
    return plan, sha


def alternatives(seed, row, menus):
    """Two independent controls. Exclude both the stock cut and already evaluated mounts."""
    used = row["sequences"]["recommended"]
    chosen = row["selected"]["recommended"]["move"]
    if (
        len(used) != 5
        or len(set(used)) != 5
        or not set(used) <= set(GEAR_ACTIONS)
        or chosen not in used
    ):
        raise ValueError("Expected five distinct attempts including the chosen one")
    rng = random.Random(f"{seed}/{row['id']}/mounts")
    mounts = rng.sample([move for move in GEAR_ACTIONS if move not in used], 3)
    rng = random.Random(f"{seed}/{row['id']}/edits")
    edits = [k for k in itertools.product(*menus) if k != retrofit.STOCK]
    return dict(mount=chosen, extra=mounts, random=[list(c) for c in rng.sample(edits, 3)])


def prepare(cfg, plan, parent_sha, adapter):
    rows = plan["requests"]
    cells = Counter(tuple(r["brief"][key] for key in ("mesh", "load", "pitch")) for r in rows)
    if (
        cfg["version"] != pipeline.VERSION
        or cfg["budget"] != 8
        or tuple(cfg["policies"]) != POLICIES
        or cfg["bootstrap"] != plan["config"]["bootstrap"]
        or set(k[0] for k in cells) != set(retrofit.MESHES)
        or len(cells) != 24
        or set(cells.values()) != {3}
        or len({r["id"] for r in rows}) != 72
    ):
        raise ValueError("Wrong integrated comparison or held-out requests")
    shuffle = lab.derangement(cfg, rows, "integrated")
    methods = []
    for i, row in enumerate(rows):
        menus = retrofit.choices(row["brief"]["mesh"])
        methods.append(
            dict(id=row["id"], shuffled=shuffle[i], **alternatives(cfg["seed"], row, menus))
        )
    return dict(
        config=cfg,
        parent_sha256=parent_sha,
        policies=methods,
        adapter=adapter,
        source=dict(
            integrated=digest(Path(__file__)),
            **{
                name: digest(Path(module.__file__))
                for name, module in (
                    ("retrofit", retrofit),
                    ("installed", installed),
                    ("pipeline", pipeline),
                    ("transfer", transfer),
                    ("policy", retrofit_policy),
                    ("measurement", lab),
                )
            },
        ),
    )


def references(recipe):
    return [(i, t["mount"], retrofit.STOCK) for i, t in enumerate(recipe["policies"])]


def measure(root, plan, sha, tasks, short, workers=0):
    """Reuse the fixed-installation validator with the recommended mount as its only anchor."""
    rows = [
        dict(row, selected=dict.fromkeys(lab.ANCHORS, row["selected"]["recommended"]))
        for row in plan["requests"]
    ]
    return lab.measure(
        root, dict(plan, requests=rows), sha, sorted(tasks), short=short, workers=workers
    )


def prompts(plan, recipe, measurements):
    for key in references(recipe):
        i, action, _ = key
        row = plan["requests"][i]
        reference = measurements[key]
        retrofit.verify_stock(row, "recommended", reference)
        req, text, choices = retrofit_policy.observation(
            row, action, next(iter(reference.values()))
        )
        yield i, req, text, choices


def infer(root, plan, recipe, measurements, adapter):
    from nanollm.posttrain.inference import Designer

    model = None
    for i, req, text, choices in prompts(plan, recipe, measurements):
        path = root / "fields" / f"{i:03d}.json"
        if not path.exists():
            if model is None:
                model = Designer.open(adapter, assembly=True)
            replay.record(
                model,
                "assembly",
                req,
                text,
                replay.groups(choices),
                adapter / "assembly.json",
                path,
            )
        if (i + 1) % 12 == 0:
            print("Proposals", i + 1, flush=True)


def rankings(plan, recipe, measurements, receipts):
    """Check every menu, including discarded placement fields, before using probabilities."""
    result = []
    if set(receipts) != {str(i) for i in range(len(plan["requests"]))}:
        raise ValueError("Incomplete or repeated proposal")
    for i, req, text, choices in prompts(plan, recipe, measurements):
        receipt = receipts[str(i)]
        data = receipt["observations"]
        if receipt["sha256"] != replay.fingerprint(data) or any(
            data[k] != v for k, v in recipe["adapter"].items()
        ):
            raise ValueError("The predictions do not match the assembly model")
        fields = replay.Recorded(data, "assembly", req).validate(text, replay.groups(choices))
        result.append(installed.additional(fields, choices))
    return result


def proposals(recipe, ranked):
    """Each arm has already paid for five trials, including the incumbent."""
    if len(ranked) != len(recipe["policies"]):
        raise ValueError("Incomplete rankings")
    arms = []
    for i, p in enumerate(recipe["policies"]):
        mount = p["mount"]
        stock = (i, mount, retrofit.STOCK)
        offers = {
            "revision": [stock],
            "extra_mounts": [stock, *((i, m, retrofit.STOCK) for m in p["extra"])],
        }
        for name, edits in (
            ("uniform", p["random"]),
            ("shuffled", ranked[p["shuffled"]]),
            ("integrated", ranked[i]),
        ):
            offers[name] = [stock, *((i, mount, tuple(c)) for c in edits)]
        for name, choices in offers.items():
            n = 1 if name == "revision" else 4
            if len(set(choices)) != n or len(choices) != n:
                raise ValueError("Duplicate or missing extra choice")
        arms.append(offers)
    return arms


def assign(arms, *, short):
    owners = defaultdict(list)
    for block in arms:
        for name, menu in block.items():
            if short:
                for j, key in enumerate(menu):
                    owners[key].append(f"{name}/{j + 5}")
            else:
                owners[menu].append(name)
    return dict(owners)


def pick(arms, short):
    def score(key):
        return transfer.scores(list(short[key].values()))["robust"]

    return [{name: max(menu, key=score) for name, menu in group.items()} for group in arms]


def lock(recipe, choices, attempts, ranks, summary, fields):
    return dict(
        study=lab.identity(recipe),
        short=summary,
        fields=lab.identity(fields),
        cuts=ranks,
        choices=[
            {
                name: dict(action=k[1], cuts=list(k[2]), slot=attempts[i][name].index(k) + 5)
                for name, k in block.items()
            }
            for i, block in enumerate(choices)
        ],
    )


def common(cfg, choices, long, left, right):
    pairs = []
    for group in choices:
        a, b = long[group[left]], long[group[right]]
        pairs.extend(
            (a[c], b[c]) for c in cfg["cases"] if a[c]["admissible"] and b[c]["admissible"]
        )
    return dict(
        count=len(pairs),
        delivery=[math.fsum(p[j]["delivery_fraction"] for p in pairs) / len(pairs) for j in (0, 1)]
        if pairs
        else None,
        load_work_ev=[math.fsum(p[j]["load_work_ev"] for p in pairs) for j in (0, 1)],
    )


def summarize(plan, recipe, choices, short, long):
    cfg = dict(
        plan["config"], **{k: recipe["config"][k] for k in ("policies", "contrasts", "primary")}
    )
    rows = []
    cases = {}
    changes = Counter()
    removed = Counter()
    for i, (row, group) in enumerate(zip(plan["requests"], choices, strict=True)):
        selected = {}
        pair = row["brief"]["mesh"]
        for name, key in group.items():
            cuts = key[2]
            code = lab.keyname(key).split("-", 1)[1]
            method = list(short[key].values())
            selected[name] = dict(
                move=code,
                calls=5 if name == "revision" else 8,
                short_utility=transfer.scores(method)["robust"],
                short_nominal_pass=method[0]["admissible"],
                short_all_pass=all(m["admissible"] for m in method),
            )
            cases[i, code] = long[key]
            changes[name] += int(cuts != retrofit.STOCK)
            for part, edit in zip(pair.split("-"), cuts, strict=True):
                library = retrofit.variants(part)
                removed[name] += len(library[0].part.atoms) - len(library[edit].part.atoms)
        rows.append(dict(row, selected=selected))
    result = transfer.summarize(dict(config=cfg, requests=rows), cases)
    for name, stats in result["policies"].items():
        stats["edited"] = changes[name]
        stats["mean_net_sites_removed"] = removed[name] / len(rows)
    for a, b in cfg["contrasts"]:
        result["contrasts"][a + "_vs_" + b]["common"] = common(cfg, choices, long, a, b)
    return result
