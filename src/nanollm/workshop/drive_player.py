"""Choose one machine before either drive runs and prepare exact simulator requests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import drive_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.rival import game

from . import drive_metrics as metrics
from . import drive_replay as replay
from . import drive_selection as data
from . import tooth_rows as rows


def machine(spec):
    if not isinstance(spec, dict) or set(spec) != set(choices.FIELDS):
        raise ValueError("Supply the machine from a two-drive request")
    return rows.Design(*(spec[k] for k in choices.FIELDS))


def from_info(info):
    """Use the action indices in a fresh DriveDuel or LiveDriveDuel reset."""
    codes = tuple(info["machines"])
    if any(data.build_code(machine(json.loads(c))) != c for c in codes):
        raise ValueError("Noncanonical machine code")
    return data.Menu(info["id"], codes, tuple(map(tuple, info["installations"])), None)


def example():
    """Same two machines and four sites as the live game in docs/two-drives.md."""
    from .drive_duel import DESIGNER, LiveDriveDuel

    base = dict(s8_mask=0, h16_mask=963, span=81.5, axial=-5.75, clock=5)
    env = LiveDriveDuel([base, dict(base, s8_mask=64)])
    try:
        return from_info(env.reset(seed=17)[1][DESIGNER])
    finally:
        env.close()


def custom(doc):
    """Read physical installations, optionally retaining exact normalized coordinates."""
    if (
        not isinstance(doc, dict)
        or set(doc) - {"machines", "installations", "normalized"}
        or not isinstance(doc.get("machines"), list)
        or not 2 <= len(doc["machines"]) <= 6
        or not isinstance(doc.get("installations"), list)
        or len(doc["installations"]) not in (4, 8)
    ):
        raise ValueError("Supply two to six machines and four or eight installations")
    machines = [machine(row) for row in doc["machines"]]
    if len(set(machines)) != len(machines):
        raise ValueError("Supply distinct machines")
    codes = tuple(choices.ordered(data.build_code(b) for b in machines))
    if "normalized" in doc and (
        not isinstance(doc["normalized"], list)
        or len(doc["normalized"]) != len(doc["installations"])
    ):
        raise ValueError("Use one normalized vector per installation")
    sites = []
    for i, site in enumerate(doc["installations"]):
        row = dict(machine=doc["machines"][0], installation=site)
        if "normalized" in doc:
            row["normalized"] = doc["normalized"][i]
        _, stress = replay.request(row)
        sites.append(tuple(stress.vector))
    return data.Menu(data.identity([codes, sites]), codes, tuple(sites), None)


def inputs(menu):
    machines = [json.loads(c) for c in menu.codes]
    item = machine(machines[0])
    return dict(
        machines=machines,
        installations=[
            replay.brief(item, game.Installation(*s))["installation"] for s in menu.sites
        ],
        normalized=list(map(list, menu.sites)),
    )


def answer(menu, policy, scores, full):
    if policy not in data.POLICIES or menu.units is not None:
        raise ValueError("Expected a selector policy and an unscored request")

    def best(v):
        if len(v) != len(menu.codes) or any(
            type(z) not in (int, float) or not math.isfinite(z) for z in v
        ):
            raise ValueError("Expected one finite Yes minus No logit per machine")
        return max(range(len(v)), key=v.__getitem__)

    i = best(scores)
    doc = inputs(menu)
    design = machine(doc["machines"][i])
    return dict(
        id=menu.id,
        policy=policy,
        menu=doc,
        prompts=menu.questions,
        scores=list(scores),
        action=i,
        full_scores=list(full),
        full_action=best(full),
        requests=[replay.brief(design, game.Installation(*s)) for s in menu.sites],
    )


def recorded(i, policy, *, selection=None, choices_sha=None):
    """Use the published decisions without touching the simulator or model."""
    selector, menus = metrics.locked(
        selection or digest(data.study.SEAL), choices_sha or digest(data.SEAL)
    )
    if type(i) is not int or not 0 <= i < len(menus) or policy not in data.POLICIES:
        raise ValueError("Unknown request or policy")
    decision = answer(
        menus[i], policy, selector["scores"][policy][i], selector["full_scores"][policy][i]
    )
    if decision["action"] != selector["choices"][policy]["suffix"][i]:
        raise ValueError("Different action from the commitment")
    return decision


def predict(menu, policy, checkpoints, folder, *, sha256=None, guard=False):
    """Stream the pinned GPT-OSS weights for one menu. Do not use simulation feedback."""
    if menu.units is not None or policy not in data.POLICIES:
        raise ValueError("Choose an unscored menu and one of the released policies")
    import torch

    from nanollm.posttrain import backbone, text

    from . import blocks
    from . import drive_fit as fit
    from . import drive_package as package

    receipt = package.verify(folder, sha256)
    base = backbone.checkpoint("gpt-oss", checkpoints)
    expected = metrics.read(folder / "training.json")["run"]["tokenizer"]
    if digest(base / "tokenizer.json") != expected:
        raise ValueError("Different tokenizer from the selector fit")
    codec = text.Encoding("gpt-oss", checkpoints)
    tokens = fit.tokenize([menu], codec)
    with blocks.Guard(mib=3840, reserve=6_000_000_000, local=guard) as check:
        net = blocks.Weights(base)
        states = fit.prefill(tokens, net, check)
        torch.cuda.empty_cache()
        model = fit.Selector(net, codec)
        if policy != "base":
            model.use(fit.reader(package.weights(folder, policy)))
        scores = fit.scores(model, states, check)[0].tolist()
        full = fit.full_scores(net, model, states, check)[0]
    return answer(menu, policy, scores, full), receipt["sha256"]


def save(dest, decision, source):
    """Leave a new directory with the selection and one nanollm drives file per site."""
    dest = Path(dest)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "selected"
        atomic_json(out / "choice.json", dict(source=source, **decision))
        atomic_json(out / "menu.json", decision["menu"])
        for i, row in enumerate(decision["requests"]):
            atomic_json(out / f"request-{i}.json", row)
        out.rename(dest)
