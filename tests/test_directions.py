import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atompile import direction, evidence, tasks
from nanollm import local_axes as axes


def geometry():
    return dict(
        source="fixture",
        object="example",
        source_row=123,
        atomic_numbers=[6, 1, 1, 6, 6],
        positions_angstrom=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1.4, 0.1, 0.5], [1.2, 1.1, -0.7]],
        forces_ev_a=[[0.8, -0.6, -1.7], *([[0, 0, 0]] * 4)],
        pbc=[False, False, False],
        method="test",
    )


def test_tied_bonds_remain_oriented_and_right_handed():
    xyz = np.array(geometry()["positions_angstrom"])
    labels = np.array(["C", "H", "H", "C", "C"])
    ref = axes.isolated(xyz, 0)
    assert ref is not None
    np.testing.assert_allclose(ref.basis.T @ ref.basis, np.eye(3), atol=1e-12)
    assert np.linalg.det(ref.basis) == pytest.approx(1)
    rng = np.random.default_rng(209)
    for _ in range(20):
        rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        order = rng.permutation(len(xyz))
        points = (xyz @ rot + rng.normal(size=3))[order]
        changed = axes.isolated(points, order.tolist().index(0))
        np.testing.assert_allclose(changed.moves, ref.moves @ rot, atol=1e-12)
        assert changed.render("C", labels[order], "method") == ref.render("C", labels, "method")
        assert order[changed.order].tolist() == ref.order.tolist()


def test_refuse_ambiguous_or_invalid_geometries():
    assert axes.local([[1, 0, 0], [0, 1, 0]]) is None  # No unique anchor
    assert axes.local([[1, 0, 0], [1.5, 0, 0], [0, 6, 0]]) is None
    assert axes.local([[0, 0, 1], [0, 1.3, 0], [0, -1.3, 0]]) is None
    with pytest.raises(ValueError):
        axes.local([[0, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError):
        axes.local([[np.nan, 1, 2]])
    with pytest.raises(ValueError):
        axes.isolated(np.eye(3), -1)


def test_projection_uses_unrounded_coordinates_and_full_target():
    row = geometry()
    question = tasks.site_prompt(row, np.random.default_rng(1), "force")
    evidence.reproduce(question, [row], None)
    item = direction.render(question, row)
    assert question.id != item.id
    assert item.group == question.group and item.split == question.split
    meta = json.loads(item.details)
    vector = np.asarray(row["forces_ev_a"][0])
    u = np.array(meta["local_to_file"]) @ vector / np.linalg.norm(vector)
    np.testing.assert_allclose(meta["alignment"], axes.SIGNED @ u)
    assert item.answer == axes.ACTIONS[np.argmax(meta["alignment"])]
    changed = dict(row, forces_ev_a=(-np.asarray(row["forces_ev_a"])).tolist())
    competitor = direction.render(question, changed)
    assert item.id == competitor.id and item.answer != competitor.answer
    direction.match(item, item)
    with pytest.raises(ValueError, match="answer"):
        direction.match(item, competitor)
    meta["alignment"][0] += 0.01
    with pytest.raises(ValueError, match="alignment"):
        direction.match(replace(item, details=json.dumps(meta)), item)


def test_sampling_uses_remaining_pool_when_a_stratum_drains():
    first = tasks.site_prompt(geometry(), np.random.default_rng(2), "force")
    groups = {
        (True, "A"): [first],
        (False, "B"): [replace(first, prompt="B")],
        (True, "C"): [replace(first, prompt="C"), replace(first, prompt="C2")],
    }
    result = list(direction.balanced(groups, 1, 10))
    assert [r.prompt[:1] for r in result] == ["E", "B", "C", "C"]


def test_token_scoring_matches_normalized_force_and_total_mass():
    import torch

    from nanollm.directions import metrics
    from nanollm.posttrain.encode import ACTIONS

    row = geometry()
    parent = tasks.site_prompt(row, np.random.default_rng(4), "force")
    ex = direction.render(parent, row)
    for example in (ex, parent):
        score = metrics.Score([example])
        logits = torch.zeros(1, len(ACTIONS))
        k = axes.ACTIONS.index(example.answer)
        logits[0, k] = np.log(2)
        other = torch.tensor([np.log(4)])
        result, answers = score.summarize(logits, other, predictions=True)
        assert result["score"] == pytest.approx(np.max(metrics.payoff(example)))
        assert result["summary"]["accuracy"] == 1
        assert answers[0]["legal_mass"] == pytest.approx(7 / (len(ACTIONS) + 5))
        assert answers[0]["probability"][k] == pytest.approx(2 / 7)


def test_radial_fit_uses_printed_geometry_and_paired_uncertainty():
    from nanollm.directions import metrics

    row = geometry()
    parent = tasks.site_prompt(row, np.random.default_rng(4), "force")
    ex = direction.render(parent, row)
    vectors = list(metrics.neighbors(ex.prompt))
    assert len(vectors) == 4 and vectors[0][0] == ("C", "H")
    # Make every target point along the nearest-neighbor axis.
    aligned = replace(ex, details=json.dumps(dict(alignment=[1, -1, 0, 0, 0, 0])), answer="A")
    model = metrics.Radial.fit([aligned] * 10)
    assert model.choose([ex.prompt]).tolist() == [0]
    settings = dict(samples=513, unit="reduced composition", seed=2)
    result = metrics.intervals(["a", "a", "b"], {"gain": [1, 1, -1]}, settings)["gain"]
    assert result["delta"] == pytest.approx(1 / 3)
    assert result["percentile95"] == [-1, 1]


def test_force_league_trains_and_resumes(tmp_path):
    import torch
    from torch import nn

    from atompile import curriculum
    from nanollm.directions import metrics
    from nanollm.posttrain import progress
    from nanollm.posttrain.adapter import SparseLoRA
    from nanollm.posttrain.boundaries import Dataset, prepare
    from nanollm.posttrain.decoder import Decoder, LoRAConfig
    from nanollm.posttrain.encode import ACTIONS
    from nanollm.posttrain.mix import Mix
    from nanollm.posttrain.optimize import Engine
    from nanollm.posttrain.runner import optimize

    pytest.importorskip("transformers")
    from test_continuation import Codec
    from test_decoder import tiny

    torch.manual_seed(1208)
    model = tiny("gpt-oss")
    model.body.embed_tokens = nn.Embedding(256, 48).requires_grad_(False)
    model.projection = nn.Linear(48, len(ACTIONS) + 2, bias=False).requires_grad_(False)
    head = SparseLoRA(48, 8, 0, scale=1.15)
    decoder = Decoder(model, LoRAConfig(2, 4, 8), head, torch.arange(len(ACTIONS)))
    row = geometry()
    ex = direction.render(tasks.site_prompt(row, np.random.default_rng(4), "force"), row)
    data = {}
    for role in ("train", "play", "validation"):
        path = tmp_path / (role + ".parquet")
        cases = [replace(ex, split=direction.split(role), prompt=f"{role} {i}") for i in range(6)]
        curriculum.write(cases, path)
        prepare(model, 2, 64, path, tmp_path, reserve=0, codec=Codec())
        dataset = Dataset.read(tmp_path, "gpt-oss", 2, 64, path, direction.split(role))
        data[role] = Mix([dataset], "cpu")
    score = metrics.Score(data["validation"].rows)
    cfg = direction.setting(Path("configs/direction.json"))
    for phase in ("sft", "rl"):
        root = tmp_path / phase
        key = progress.initialize(root, {"phase": phase})
        cfg[phase].update(epochs=2, batch=4)

        def setup(phase=phase):
            return Engine(
                decoder,
                cfg,
                phase,
                data["train"],
                data["play"],
                referee=metrics.referee(data["play"]),
            )

        assert optimize(setup(), data["validation"], score, root, key, max_updates=1) is None
        result = optimize(setup(), data["validation"], score, root, key)
        assert result["duels"] == (2 * 6 * cfg["rl"]["group"] if phase == "rl" else 0)
        assert result["epochs"] == 2


def test_manual_and_replayed_step_only_change_one_site(tmp_path):
    from atompile.fetch import atomic_json, digest
    from nanollm import cli, sites
    from nanollm.directions import move
    from nanollm.replay import fingerprint as checksum

    frame = Path("examples/contacts/h15558-2-damped.xyz")
    args = cli.parser().parse_args(
        ["step", str(frame), str(tmp_path / "manual"), "--center", "28", "--choice", "C"]
    )
    result = move.run(args)
    _, xyz = sites.read_xyz(frame)
    _, shifted = sites.read_xyz(args.output / "moved.xyz")
    assert np.array_equal(np.delete(xyz, 28, axis=0), np.delete(shifted, 28, axis=0))
    assert np.linalg.norm(xyz[28] - shifted[28]) == pytest.approx(0.005)
    with pytest.raises(FileExistsError):
        move.run(args)
    sample = dict(
        frame=digest(frame),
        center=28,
        id=tasks.fingerprint(result["prompt"]),
        legal_mass=0.9,
        probability=[0.1, 0.1, 0.5, 0.1, 0.1, 0.1],
        choice="C",
        energy_ev={"0.005": [0.1, 0.02, -0.05, 0.1, 0, -0.02]},
    )
    data = dict(
        format="local-contact-v1", policy="test", adapter_sha256="manual", responses=[sample]
    )
    args.recorded = tmp_path / "trial.json"
    args.output = tmp_path / "replay"
    args.choice = None
    atomic_json(args.recorded, dict(data=data, sha256=checksum(data)))
    replay = move.run(args)
    assert replay["answer"] == "C" and replay["measured_gfn2_xtb_delta_ev"] == -0.05
    assert replay["output_sha256"] == result["output_sha256"]
    args.output = tmp_path / "mismatch"
    args.center = 20
    with pytest.raises(ValueError, match="no unique"):
        move.run(args)
    assert not args.output.exists()


def test_energy_driver_uses_finite_step_not_unchecked_gradient():
    from nanollm.directions import analysis

    row = geometry()
    parent = tasks.site_prompt(row, np.random.default_rng(4), "force")
    movements = []
    for step in axes.STEPS:
        for i, label in enumerate(axes.ACTIONS):
            movements.append(
                dict(
                    frame="file",
                    fragment=parent.source,
                    center=parent.source_rows[0],
                    step_angstrom=step,
                    answer=label,
                    input_sha256=parent.object,
                    direction=axes.SIGNED[i],
                    change_ev=-1e-3 if label == "C" and step < 0.01 else 1e-3,
                )
            )
    result = analysis.driver([parent], "file", {"demo": np.array([2])}, movements, {})
    assert result["0.005"]["aggregate"]["demo"]["lower"] == 1
    assert result["0.025"]["aggregate"]["demo"]["lower"] == 0
    assert result["0.025"]["aggregate"]["stay"]["mean_mev"] == 0
    movements[0]["direction"] = axes.SIGNED[1]
    with pytest.raises(ValueError, match="model action"):
        analysis.driver([parent], "file", {}, movements, {})
