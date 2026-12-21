"""Transfer the learned edit distributions to the installed S8, H16, S16 and S32 parts."""

from __future__ import annotations

import math
from collections import defaultdict
from types import SimpleNamespace

from atompile.fetch import digest
from nanollm import replay
from nanollm.posttrain.moving_arena import MovingBrief
from nanollm.synthesis import questions, space

from . import retrofit, transfer
from . import retrofit_study as lab


def observation(row, action, reference):
    """Use just the unedited nominal two-pitch result, relative to the installed register."""
    brief = MovingBrief(**row["brief"])
    mount = retrofit.fixed_mount(brief, action)
    w = dict(
        pair=brief.mesh, span=mount.span, axial=mount.axial, load=brief.load, pitch=brief.pitch
    )
    spec = dict(window=w, support=brief.support, goal=brief.goal)
    request = SimpleNamespace(window=SimpleNamespace(**w), support=brief.support, goal=brief.goal)
    prompt = questions.prompt(request, reference)
    follower_teeth = int(brief.mesh.split("-")[1][1:])
    choices = (
        *retrofit.choices(brief.mesh),
        tuple(range(9)),
        tuple(range(7)),
        tuple(range(follower_teeth)),
    )
    return dict(**spec, installed_clock=mount.clock, id=row["id"]), prompt, choices


def top_edits(fields, menus, budget):
    """Marginalize mounting choices before ranking distinct driver and follower edits."""
    first, second = fields[:2]
    a, b = menus[:2]
    if (
        len(first["logp"]) != len(a)
        or len(second["logp"]) != len(b)
        or not 1 <= budget <= len(a) * len(b)
    ):
        raise ValueError("Invalid edit menu or budget")
    pairs = sorted(
        (-(x + y), i, j)
        for i, x in zip(a, first["logp"], strict=True)
        for j, y in zip(b, second["logp"], strict=True)
    )
    if not all(math.isfinite(score) for score, _, _ in pairs):
        raise ValueError("Nonfinite edit log probability")
    return [[i, j] for _, i, j in pairs[:budget]]


def record(plan, recipe, root, sha, adapter, *, designer=None):
    """Read each verified intact reference before evaluating its recorded probabilities."""
    manifest = adapter / "assembly.json"
    meta = transfer.read(manifest)
    if meta["format"] != "assembly-v1" or meta["fields"] != list(space.FIELDS):
        raise ValueError("Expected a joint adapter")
    choices = meta["choices"]["S8-S16"]
    for menus in recipe["menus"].values():
        if any(not set(m) <= set(c) for m, c in zip(menus, choices[:2], strict=True)):
            raise ValueError("Untrained cut label")
    name = "adapter_model.safetensors"
    if digest(adapter / name) != meta["files"][name]:
        raise ValueError("Assembly weights mismatch")
    refs, _ = lab.measure(root, plan, sha, lab.inputs(recipe, stock=True), short=True)
    readings = {}
    files = {}
    fields_mass = []
    for count, key in enumerate(sorted(refs), 1):
        i, action, _ = key
        data = refs[key]
        request, prompt, menus = observation(plan["requests"][i], action, next(iter(data.values())))
        path = root / "observations" / (lab.keyname(key) + ".json")
        if designer is not None and not path.exists():
            replay.record(
                designer, "assembly", request, prompt, replay.groups(menus), manifest, path
            )
        observation_data = replay.Recorded.open(path, "assembly", request)
        item = observation_data.data
        if (
            item["adapter_sha256"] != digest(manifest)
            or item["revision"] != meta["revision"]
            or item["weights_sha256"] != meta["files"][name]
            or item["model"] != meta["model"]
            or item["checkpoint"] != meta["choice"]["recommended"]
        ):
            raise ValueError("Wrong assembly model or decision")
        fields = observation_data.validate(prompt, replay.groups(menus))
        readings[i, action] = top_edits(fields, menus, recipe["config"]["budget"])
        files[path.name] = digest(path)
        fields_mass.append(sum(x["mass"] for x in fields[:2]))
        if designer is not None and (count % 10 == 0 or count == len(refs)):
            print("Recorded", count, "of", len(refs), "mounts", flush=True)
    rankings = {
        k: [readings[i, r["move"]] for i, r in enumerate(rows)]
        for k, rows in recipe["arms"].items()
    }
    info = dict(
        study=sha,
        adapter=digest(manifest),
        weights=meta["files"][name],
        recommended=meta["choice"]["recommended"],
        observations=len(readings),
        files_sha256=lab.identity(files),
        mean_edit_mass=sum(fields_mass) / len(fields_mass),
        rankings=rankings,
    )
    lab.write_once(root / "policy.json", info, create=designer is not None)
    return rankings


def candidates(row, arm, ranked, i):
    return dict(
        intact=[retrofit.STOCK],
        model=ranked[arm][i],
        uniform=row["uniform"],
        shuffled=ranked[arm][row["shuffled"]],
    )


def select(recipe, ranked, short):
    """Ties always go to the earlier proposal, including for the controls."""
    choices = {}
    tasks = set()
    for arm, rows in recipe["arms"].items():
        picks = choices[arm] = []
        for i, row in enumerate(rows):
            action = row["move"]
            menus = candidates(row, arm, ranked, i)
            selected = {}
            for label in recipe["config"]["policies"]:
                name, _, n = label.partition("_")
                count = int(n) if n else 1
                keys = [(i, action, tuple(c)) for c in menus[name][:count]]
                if len(set(keys)) != count:
                    raise ValueError("Missing or repeated offered cuts")
                best = max(keys, key=lambda k: transfer.scores(list(short[k].values()))["robust"])
                values = list(short[best].values())
                tasks.add(best)
                selected[label] = dict(
                    move=lab.keyname(best),
                    cuts=list(best[2]),
                    calls=count,
                    short_utility=transfer.scores(values)["robust"],
                    short_nominal_pass=values[0]["admissible"],
                    short_all_pass=all(v["admissible"] for v in values),
                )
            picks.append(selected)
    return choices, sorted(tasks)


def summarize(plan, recipe, picks, long):
    """Use the original complete-cycle estimator and request strata for both anchors."""
    config = recipe["config"]
    cfg = dict(plan["config"], policies=config["policies"], contrasts=config["contrasts"])
    tables = {}
    for anchor in lab.ANCHORS:
        reqs = []
        cycles = {}
        counts = defaultdict(list)
        removed = defaultdict(list)
        for i, row in enumerate(plan["requests"]):
            selected = picks[anchor][i]
            reqs.append(dict(row, selected=selected))
            action = recipe["arms"][anchor][i]["move"]
            pair = row["brief"]["mesh"]
            original = retrofit.mesh(pair, retrofit.STOCK)
            atoms = len(original.driver.atoms) + len(original.follower.atoms)
            for arm, choice in selected.items():
                cuts = tuple(choice["cuts"])
                gears = retrofit.mesh(pair, cuts)
                counts[arm].append(cuts != retrofit.STOCK)
                removed[arm].append(atoms - len(gears.driver.atoms) - len(gears.follower.atoms))
                cycles[i, choice["move"]] = long[i, action, cuts]
        table = transfer.summarize(dict(config=cfg, requests=reqs), cycles)
        for arm, stats in table["policies"].items():
            stats.update(edited=sum(counts[arm]), net_atom_reduction=sum(removed[arm]) / len(reqs))
        tables[anchor] = table
    return tables
