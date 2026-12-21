"""Measure one to five attempts with frozen language models, revisions and controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.moving_arena import game_for
from nanollm.search.audit import Panel
from nanollm.search.learn import evaluate
from nanollm.search.model import Editor
from nanollm.search.table import Pool, briefs
from nanollm.search.trial import restore


def read(path):
    return json.loads(path.read_bytes())


def predicted_moves(path, expected, rows, budget):
    if digest(path) != expected:
        raise ValueError("Changed model predictions")
    records = read(path)
    lookup = {r["id"]: r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate prediction")
    chosen = []
    for e in rows:
        record = lookup[e.id]
        actions = record["moves"]
        if (
            (record["task"], record["group"], record["answer"]) != (e.task, e.group, e.answer)
            or len(set(actions)) != budget
            or len(actions) != budget
        ):
            raise ValueError("Mismatched test row or ranking")
        chosen.append([e.actions.index(a) for a in actions])
    return np.asarray(chosen, dtype=np.int64)


def test_inputs(language, editor, data, recipe):
    decision = read(language / "locked.json")
    primary = read(language / "test/result.json")
    if primary["selection"] != decision:
        raise ValueError("Different checkpoint lock")
    editor_selection = read(editor / "locked.json")
    settings = recipe["settings"]
    test = Pool.load("test", settings["mix"], data)
    sites = {row.id for row in test.rows}
    groups = {row.group for row in test.rows}
    for role in ("train", "play", "validation"):
        data_rows, hashes = briefs(data, role)
        if hashes != recipe["prompt_files"][role] or any(
            r.id in sites or r.group in groups for r in data_rows
        ):
            raise ValueError("Changed training input or overlap with test")
    if not set(test.inputs.values()) <= {
        r["recipe"]["input_sha256"] for r in primary["test_files"]
    }:
        raise ValueError("Different test questions")
    files = {}
    for key in ("pretrained", "supervised", "self_play"):
        path = language / "test" / (key + ".json")
        files[key] = predicted_moves(
            path, primary["results"][key]["predictions_sha256"], test.rows, settings["budget"]
        )
    sources = dict(
        recommended=decision["recommended"],
        editor_epoch=editor_selection["rl"]["epoch"],
        editor=digest(editor / "locked.json"),
        language=digest(language / "locked.json"),
        baseline=digest(language / "test/result.json"),
        test=test.inputs,
    )
    return test, files, sources


def put(root, key, pool, moves, record):
    path = root / (key + ".json")
    output = [
        dict(id=r.id, task=r.task, actions=[r.actions[j] for j in ids])
        for r, ids in zip(pool.rows, moves, strict=True)
    ]
    atomic_json(path, output)
    record["actions_sha256"] = digest(path)


def run(args):
    editor = restore(args.editor)
    recipe = read(args.editor / "recipe.json")
    selection = read(args.editor / "locked.json")
    settings = recipe["settings"]
    sft = Editor(settings)
    saved = args.editor / "sft.safetensors"
    if selection["sft"]["sha256"] != digest(saved):
        raise ValueError("Changed supervised control")
    sft.load_state_dict(load_file(saved))
    sft.requires_grad_(False).eval()

    test, files, sources = test_inputs(args.language, args.editor, args.data, recipe)
    panel = Panel(test, map(game_for, test.rows))
    out = args.editor / "test"
    out.mkdir(parents=True, exist_ok=True)
    budget = settings["budget"]
    report = {"uniform": panel.baseline(budget, detail=True)}

    def run_policy(key, model, *, initial=None, feedback=True):
        opening = None if initial is None else torch.as_tensor(initial)
        metrics, choices = evaluate(model, test, opening=opening, feedback=feedback)
        moves = choices.numpy()
        if initial is not None and not np.array_equal(moves[:, 0], initial):
            raise ValueError("Editor changed the opening")
        result = panel.policy(moves, detail=True)
        if not np.allclose(metrics["best"], result["utility"], atol=2e-6) or not np.allclose(
            metrics["feasible"], result["visited"], atol=2e-6
        ):
            raise ValueError("Trace mismatch")
        put(out, key, test, moves, result)
        report[key] = result
        return moves

    run_policy("editor_sft", sft)
    alone = run_policy("editor", editor)
    blind = run_policy("editor_blind", editor, feedback=False)
    if not np.array_equal(alone[:, 0], blind[:, 0]):
        raise ValueError("Different initial programs")
    for label, proposals in files.items():
        first = proposals[:, 0]
        base = panel.policy(proposals, detail=True)
        put(out, label, test, proposals, base)
        report[label] = base
        report[label + "_random"] = panel.baseline(budget, opening=first)
        run_policy(label + "_revised", editor, initial=first)
        run_policy(label + "_blind", editor, initial=first, feedback=False)
    for name, values in report.items():
        print(
            f"{name:24s} {values['area']:+.5f} {values['utility'][-1]:+.5f} {values['returned'][-1]:.4f}"
        )
    atomic_json(
        args.report,
        dict(
            sources=sources,
            settings=settings,
            policies=report,
            interpretation=dict(
                utility="best measured utility by call",
                visited="any feasible attempt",
                returned="feasibility of first maximum-utility attempt",
                area="mean across call budgets",
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", type=Path, default=Path("runs/editor"))
    parser.add_argument("--language", type=Path, default=Path("runs/continuation/gpt-oss"))
    parser.add_argument("--data", type=Path, default=Path(".local/trial"))
    parser.add_argument("--report", type=Path, default=Path("reports/revision-test.json"))
    run(parser.parse_args())
