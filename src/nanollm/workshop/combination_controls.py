"""Build prompts and check interaction baselines on the original training tables only."""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import tooth_combinations as q
from atompile.fetch import digest

from . import pattern_teacher as t

a, c, game, sweep = t.a, t.c, t.game, t.sweeps
TRAIN = game.requests("train")
RULES = Path("configs/tooth-combinations.json")
PIN = "ad3cae54c74b4d43523799e7de8717c77b708dae32456c3713d36a6f134c5fb0"
PLAN = Path("reports/combination-inputs.json")
REPORT = Path("reports/combination-controls.json")
TRAINING = Path("reports/combination-probes.json.gz")
OBS = Path("reports/combination-observations.json")
PROBES = Path("reports/combination-observations.json.gz")
LIMIT = 12_000_000


@lru_cache(maxsize=1)
def settings():
    cfg = sweep.verify_file(RULES, PIN)
    group = cfg["test"]
    if (
        cfg["lineage"]["game_sha256"] != a.PIN
        or tuple(cfg["rules"]) != q.ARMS
        or group
        != dict(
            offsets_milliangstrom=[list(x) for x in q.OFFSETS],
            registers=list(game.REGISTERS),
            first_pN_nm=q.FIRST,
            bands=q.BANDS,
            step_pN_nm=game.STEP,
            orders=list(q.ORDERS),
            grids=[0, 1],
            angles=512,
        )
    ):
        raise ValueError("Changed comparison")
    return cfg


@lru_cache(maxsize=1)
def source():
    return dict(
        protocol=PIN, modules={**a.modules(q, c, game, c.ring, t), __name__: digest(Path(__file__))}
    )


def site(request):
    return request.span, request.axial, request.register


def nearest(request, omit=False):
    return min(
        (request.distance(row), j)
        for j, row in enumerate(TRAIN)
        if row.register == request.register and (not omit or site(row) != site(request))
    )[1]


def teacher():
    known = settings()["lineage"]
    book = t.restore(known["targets"])
    if book["training"] != known["training"]:
        raise ValueError("Mismatched targets")
    return book["solutions"]


def plan():
    sweep.f.check()
    cfg = settings()
    ref = teacher()
    security = a.restore(sweep.LEDGER)
    if (
        set(q.LOCATIONS) & {site(r) for part in game.PARTS for r in game.requests(part)}
        or len(set(q.TEST)) != len(q.TEST)
        or len(q.TEST) != 480
        or not all(r.span >= 81400 for r in q.TEST)
        or set(signed()).intersection(k for part in game.PARTS for k in c.torques(part))
        or len(security["drift_ids"]) != 17619
    ):
        raise ValueError("Expected new requests in the certified envelope")
    return dict(
        version=cfg["version"],
        **source(),
        lineage=cfg["lineage"],
        train=a.stamp([asdict(x) for x in TRAIN]),
        grids=cfg["test"]["grids"],
        tests=[
            dict(**asdict(r), neighbor=nearest(r), draft=ref["register"][str(r.register)]["word"])
            for r in q.TEST
        ],
        loads=list(signed()),
        order=list(q.ORDERS),
        probes=49,
    )


def signed():
    return game.levels(q.FIRST, q.BANDS + 3)


def training_panels(root):
    spec = settings()["lineage"]
    ledger = sweep.validate(root, "train", spec["training"])
    if ledger["control"] != spec["calibration"]:
        raise ValueError("Different calibration")
    return [c.windows(t.panel(root, i).sums()) for i in range(game.SIZE["train"])]


def omitted(panels, excluded, reverse):
    """Each of the eight training displacements takes a turn out of the register fit."""
    components = []
    for p in panels:
        # A site has 16 bands, each with 8 loads. Sum across sites in Python.
        table = sum(c.band(p, k).sum(0) for k in range(game.BANDS["train"]))
        components.append(dict(zip(c.WINDOWS, table.tolist(), strict=True)))
    result = []
    for j in range(len(panels)):
        matrix = c.merged([part for k, part in enumerate(components) if j != k and j % 8 == k % 8])
        result.append(c.optimum(matrix, excluded, reverse=reverse)["word"])
    return result


def neighbor(panels, reference, k):
    i, j = divmod(k, game.BANDS["train"])
    return reference["targets"][k]["word"], c.band(panels[i], j)


def scores(probe, terms, words, exact, excluded):
    seq = np.stack([q.digits(word) for word in words.values()])
    real = q.observed(terms, seq)
    estimated = probe.add(seq)
    metrics = {}
    target = q.digits(exact)
    for name, digits, y, z in zip(words, seq, real, estimated, strict=True):
        changed = not np.array_equal(y, z)
        if name in ("draft", "single", "separate") and changed:
            raise ValueError("Unexpected interaction for separated substitutions")
        illegal = game.read(words[name]) in excluded
        cost = y + int(illegal) * probe.fine
        metrics[name] = dict(
            mean=float(cost.mean() / probe.denom),
            worst=float(cost.max() / probe.denom),
            different=int(changed),
            edits=int((digits != probe.start).sum()),
            max_error=float(abs(y - z).max() / probe.denom),
            exact=int(np.array_equal(digits, target)),
            matches=int((digits == target).sum()),
            illegal=int(illegal),
        )
    return metrics


def totals(records):
    def group(rows):
        return dict(
            requests=len(rows),
            edits=sum(x["edits"] for x in rows),
            exact=sum(x["exact"] for x in rows),
            illegal=sum(x["illegal"] for x in rows),
            matches=sum(x["matches"] for x in rows),
            different=sum(x["different"] for x in rows),
            **{
                key: sum(x[key] for x in rows) / len(rows) for key in ("worst", "mean", "max_error")
            },
        )

    return {name: group([v[name] for v in records]) for name in records[0]}


def seal(prompts, path, repeat):
    document = a.WRITE(prompts)
    if len(document) > LIMIT:
        raise ValueError("Probe recording too large")
    if repeat:
        if restore(path) != prompts:
            raise ValueError("Changed observations")
    else:
        if path.exists():
            raise ValueError("Use a new observation file")
        a.scan.write_once(path, gzip.compress(document, compresslevel=6, mtime=0), False)
    return digest(path)


def restore(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Missing or large observation archive")
    with gzip.open(path, "rb") as stream:
        data = stream.read(LIMIT + 1)
    if len(data) > LIMIT or a.WRITE(json.loads(data)) != data:
        raise ValueError("Oversized or noncanonical probe recording")
    return json.loads(data)


def prompt_list(probes, part, ordering):
    qs = {"train": TRAIN, "test": q.TEST}[part]
    return [q.prompt(task, probe, ordering) for task, probe in zip(qs, probes, strict=True)]


def stamps(probes, part):
    return {order: a.stamp(prompt_list(probes, part, order)) for order in q.ORDERS}


def observations(part, seal):
    file, location, phases = {"train": (REPORT, TRAINING, 1), "test": (OBS, PROBES, 2)}[part]
    report = sweep.verify_file(file, seal)
    if (
        report["raw"] != digest(location)
        or report["plan"] != digest(PLAN)
        or report["source"] != source()
    ):
        raise ValueError("Changed feedback")
    data = restore(location)
    probes = [q.Feedback.unpack(row) for row in data]
    if any(p.phases != phases for p in probes) or stamps(probes, part) != report["prompts"]:
        raise ValueError("Different question text")
    return probes


def train(root, pin, repeat):
    if sweep.verify_file(PLAN, pin) != plan():
        raise ValueError("Different plan")
    reference = teacher()
    blocked = t.excluded()
    tables = training_panels(root)
    left = omitted(tables, blocked, repeat)
    both, held, probes = [], [], []
    for row, request in enumerate(TRAIN):
        i, j = divmod(row, game.BANDS["train"])
        k = nearest(request, omit=True)
        terms = c.band(tables[i], j)
        original = reference["register"][str(request.register)]["word"]
        here = q.Feedback.measure(original, terms, 1)
        probes.append(here)
        ex = reference["targets"][row]["word"]
        if int(q.observed(terms, q.digits(ex)[None]).sum()) != reference["targets"][row]["cost"]:
            raise ValueError("Changed target cost")
        both.append(
            scores(here, terms, dict(**q.candidates(here, blocked), target=ex), ex, blocked)
        )
        blind = q.Feedback.measure(left[i], terms, 1)
        candidates = q.menu(blind, *neighbor(tables, reference, k), blocked, repeat)
        held.append(scores(blind, terms, candidates, ex, blocked))
        if (row + 1) % 64 == 0:
            print("checked" if repeat else "assembled", row + 1, "of", len(TRAIN), flush=True)
    return dict(
        plan=pin,
        source=source(),
        in_sample=totals(both),
        omitting_offsets=totals(held),
        drafts=left,
        raw=seal([p.pack() for p in probes], TRAINING, repeat),
        prompts=stamps(probes, "train"),
    )
