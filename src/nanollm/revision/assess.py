"""Closed-loop test. Each policy receives measurements from its own previous calls."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from atompile.fetch import digest
from atompile.tasks import fingerprint
from nanollm.directions.study import source
from nanollm.posttrain import boundaries, holdout
from nanollm.posttrain.encode import ACTIONS
from nanollm.posttrain.text import Encoding
from nanollm.search.learn import evaluate
from nanollm.search.table import Pool
from nanollm.search.trial import restore

from . import lesson, outcomes, study
from . import questions as q
from .episode import State
from .outcomes import CYCLES, TEST
from .questions import QUESTIONS, STEPS, read, store_json

EDITOR = Path("runs/editor")


def inputs(rows, codes, visible):
    result = []
    for ex, history in zip(rows, codes, strict=True):
        state = State(ex, tuple(history), visible)
        text = state.text()
        result.append(SimpleNamespace(prompt=text, actions=state.legal, id=fingerprint(text)))
    return result


@torch.no_grad()
def predict(model, decoder, codec, budget, rows):
    """Use native causal forward passes with a fresh prefix at every move."""
    device = model.projection.weight.device
    scores = torch.empty(len(rows), len(ACTIONS), device=device)
    other = torch.empty(len(rows), device=device)
    seen = []
    for i, batch in enumerate(boundaries.partitions(codec, rows, budget), 1):
        keys, tokens, lengths = boundaries.padded(batch, codec.pad, device)
        states = model.hidden(tokens)
        scores[keys], other[keys] = decoder.logits(
            states[torch.arange(len(keys), device=device), lengths - 1]
        )
        seen.extend(keys)
        if i % 15 == 0 or len(seen) == len(rows):
            print("Predicted", len(seen), "of", len(rows), flush=True)
    if sorted(seen) != list(range(len(rows))):
        raise ValueError("Incomplete predictions")
    return lesson.ranks(rows, scores, other)


def editor_actions(rows, opening):
    editor = restore(EDITOR)
    pool = Pool.create(rows, {"drive": 1.0})
    indexes = torch.tensor([row.actions.index(m[0]) for row, m in zip(rows, opening, strict=True)])
    result = {}
    for key, start in (("editor", None), ("revised", indexes)):
        _, moves = evaluate(editor, pool, opening=start)
        result[key] = [
            [ex.actions[i] for i in values] for ex, values in zip(rows, moves.tolist(), strict=True)
        ]
    return result


def predict_cached(tag, condition, rows, forward, files):
    """Validate input identities and the exact weight choice at each resume point."""
    file = TEST / (tag + ".json")
    if not file.exists():
        if forward is None:
            raise FileNotFoundError(file)
        print(tag, condition, flush=True)
        predictions = forward(rows)
        store_json(file, dict(condition=condition, output=predictions))
    data = read(file)
    if data["condition"] != condition:
        raise ValueError("Different test checkpoint or input")
    for row, item in zip(rows, data["output"], strict=True):
        if (
            item["id"] != row.id
            or len(item["actions"]) != 5
            or len(set(item["actions"])) != 5
            or not set(item["actions"]) <= set(row.actions)
            or not 0 <= item["probability"] <= 1
            or not 0 <= item["legal_mass"] <= 1
        ):
            raise ValueError("Test prompt, legal menu or output changed")
    files[file.name] = digest(file)
    return data["output"]


def rollout(cfg, choice, rows, forward=None, use=None):
    pick = choice["recommended"]
    lineage = dict(
        lock=digest(study.LOCK),
        questions=digest(QUESTIONS / "test.json"),
        editor=digest(EDITOR / "locked.json"),
        code=digest(Path(__file__)),
        metric=digest(Path(outcomes.__file__)),
        revision=choice["revision"],
    )
    files = {}
    parent = predict_cached(
        "parent", dict(**lineage, weights=choice["source"]), rows, forward, files
    )
    selection = [e["actions"] for e in parent]
    opening = [moves[:1] for moves in selection]
    proposals = dict(opening=opening, ranking=selection)
    editor = editor_actions(rows, opening)
    files["editors.json"] = store_json(TEST / "editors.json", editor)
    proposals.update(editor)
    diagnostics = {}
    for name in ("supervised", "self_play", "blind"):
        weights = choice["alternatives"][pick if name == "blind" else name]
        if use is not None:
            use(weights)
        record = [v[:] for v in opening]
        visible = name != "blind"
        stats = []
        for k in STEPS:
            active = inputs(rows, record, visible)
            result = predict_cached(
                f"{name}-{k}",
                dict(**lineage, weights=weights, visible=visible, step=k),
                active,
                forward,
                files,
            )
            for actions, item in zip(record, result, strict=True):
                actions.append(item["actions"][0])
            stats.append(
                {
                    field: sum(p[field] for p in result) / len(result)
                    for field in ("legal_mass", "probability")
                }
            )
        diagnostics[name] = stats
        proposals[name] = record
    proposals["screen"] = [list(ex.actions) for ex in rows]
    summary, scored = outcomes.summarize(cfg, rows, proposals, pick)
    return dict(
        selection=choice,
        inputs=lineage,
        files=files,
        diagnostics=diagnostics,
        summary=summary,
        scored=store_json(TEST / "scored.json", scored),
    ), scored


@torch.no_grad()
def run(plan, *, verify=False):
    choice = study.lock(plan)
    cfg = q.settings()
    rows = q.prepare_test(cfg, study.LOCK)
    local = study.local_plan(plan)
    adapter = plan.args.adapter
    if not verify:
        model, decoder = study.intact(plan)
        parent, _ = source(plan)
        holdout.restore_full(plan, decoder, parent["alternatives"][parent["recommended"]])
        codec = Encoding(plan.name)

        def use(weights):
            holdout.restore_full(local, decoder, weights)

        def predict_batch(batch):
            return predict(model, decoder, codec, plan.budget, batch)

        report, scored = rollout(cfg, choice, rows, predict_batch, use)
        report["adapter"] = holdout.export_model(local, decoder, choice, adapter)
    else:
        if not (TEST / "result.json").is_file():
            raise FileNotFoundError("Complete the test before verification")
        report, scored = rollout(cfg, choice, rows)
        info = read(adapter / "designer.json")
        if info["choice"] != choice or any(
            digest(adapter / k) != v for k, v in info["files"].items()
        ):
            raise ValueError("Different adapter")
        report["adapter"] = info["files"]
    store_json(TEST / "result.json", report)
    plan = outcomes.cycle_plan(rows, scored, report)
    sha = outcomes.transfer.write_plan(CYCLES, plan)
    print("Complete cycle plan", sha, flush=True)
    for key, v in report["summary"]["policies"].items():
        print(key, round(v["mean_utility"], 7), v["feasible"], "of", v["requests"])
