import copy

import numpy as np
import pytest
import torch

from nanollm.gears.parts import REFERENCE
from nanollm.library import analysis, physical, policy, ranking, testset
from nanollm.synthesis import space


def test_deploy_ranking_agrees_with_pytorch():
    menus = [[0, 1, 4], [0, 6, 8], list(range(9)), list(range(7)), list(range(8))]
    board = [list(space.CENTER), [1, 8, 0, 1, 3], [4, 6, 1, 1, 2]]
    rng = np.random.default_rng(3214)
    y = torch.full((1, 5, 10), -1e30, dtype=torch.float64)
    fields = []
    for j, menu in enumerate(menus):
        v = torch.as_tensor(rng.normal(size=len(menu))).log_softmax(0)
        y[0, j, menu] = v
        fields.append(v.tolist())
    scores = ranking.distribution(menus, fields, board)
    expected = policy.joint(y, torch.tensor([board]))
    assert [a["library_log_probability"] for a in scores] == pytest.approx(expected[0].tolist())
    assert ranking.best(scores) == int(expected.argmax())
    with pytest.raises(ValueError):
        ranking.distribution(menus, fields, [*board, board[0]])
    with pytest.raises(ValueError):
        ranking.distribution(menus, fields, [[2, 8, 0, 1, 3]])
    with pytest.raises(ValueError):
        ranking.distribution(menus, fields[:-1], board)


def test_unique_controls():
    menus = [[0, 1], [0, 1], [4], [3], [0]]
    programs = [list(space.CENTER), [1, 1, 4, 3, 0]]
    a = [[float(np.log(x)) for x in [0.51, 0.49]]] * 2 + [[0]] * 3
    b = [a[0][::-1]] * 2 + [[0]] * 3
    prediction = dict(restricted=a, supervised=b, self_play=a)
    result = ranking.decisions(menus, programs, prediction, 1, "supervised")
    assert result["programs"] == programs
    assert result["actions"] == dict(
        restricted=0,
        supervised=1,
        self_play=0,
        recommended=1,
        center=0,
        fixed=1,
        original=0,
        adjusted=1,
    )
    prediction["restricted"] = [a[0], b[1], *a[2:]]
    result = ranking.decisions(menus, programs, prediction, 0, "self_play")
    assert len(result["programs"]) == 3
    assert result["actions"]["original"] == 2
    assert result["actions"]["recommended"] == 0


def test_uniform_is_an_exact_expectation_and_oracle_is_restricted():
    cfg = physical.read(physical.PLAN)
    cfg.update(size=2)
    cfg["bootstrap"].update(draws=100)
    reqs = [
        space.Request(space.Window("S8-S16", 80, i, 420, 30), 6, "delivery") for i in range(-1, 3)
    ]

    def attempt(u):
        m = dict(
            accurate=True,
            admissible=u > 0,
            status="completed",
            delivery_fraction=0.5,
            peak_reaction_nn=2,
            peak_phase_teeth=0.1,
            utility=u,
        )
        return dict(outcomes=[m] * 4, utility=u, program=[int(u > 0), 0, 4, 3, 0])

    row = dict(attempts=[attempt(-0.2), attempt(0.6), attempt(0.7)])
    action = dict(
        restricted=0,
        supervised=0,
        self_play=1,
        recommended=1,
        center=0,
        fixed=1,
        original=2,
        adjusted=1,
    )
    out = analysis.describe(cfg, reqs, [row] * 4, [action] * 4)
    assert out["methods"]["oracle"]["score"] == 0.6
    assert out["methods"]["uniform"]["score"] == pytest.approx(0.2)
    assert out["methods"]["uniform"]["pass_count"] == 8
    assert out["methods"]["original"]["score"] == 0.7
    comp = out["comparisons"]["recommended-restricted"]
    assert comp["score"]["interval"] == pytest.approx([0.8, 0.8])
    assert comp["common_pass"]["conditions"] == 0
    assert comp["pass_rate"]["difference"] == 1
    assert out["comparisons"]["recommended-original"]["common_pass"]["conditions"] == 16
    with pytest.raises(ValueError):
        analysis.samples(cfg, reqs[:3])


@pytest.mark.skipif(not REFERENCE.is_file(), reason="Requires the gear simulator")
def test_training_fixture_rehearses_cycle_and_audit(tmp_path):
    cfg = physical.read(physical.PLAN)
    # An old training window, outside the fresh evaluation grid.
    old = physical.read(physical.PREVIOUS)
    w = space.windows(old, "supervision", "S8-S8")[0]
    req = space.Request(w, 6, "delivery")
    cfg["size"] = 2
    cfg["test"].update(pitches=1, dt=0.02)
    item = dict(index=0, request=req.record(), programs=[list(space.CENTER), [1, 1, 4, 3, 0]])
    domain = space.Domain()
    args = cfg, domain, [req], [item], tmp_path, "fixture"
    rows, trial = testset.panel(*args, workers=2)
    assert trial["physical"] == 8 and trial["programs"] == 2
    assert testset.panel(*args, workers=0) == (rows, trial)
    altered = copy.deepcopy(rows[0])
    altered["attempts"][0]["outcomes"][0]["utility"] = 99
    with pytest.raises(ValueError):
        list(testset.verify_episode(cfg, domain, [req], altered, item, 0))
    with pytest.raises(ValueError):
        testset.panel(*args[:-1], "changed", workers=0)


def test_recording_checks_whole_library_and_program(tmp_path):
    import runpy
    from types import SimpleNamespace

    from atompile.fetch import atomic_json, digest
    from nanollm import replay
    from nanollm.cli import parser
    from nanollm.library import design

    folder = tmp_path / "observation"
    command = parser().parse_args(["compose", "example.json", "out", "--recorded", str(folder)])
    assert command.recorded == folder and command.budget == 1
    spec = space.Request(space.Window("S8-S16", 80, 0, 810, 40), 8, "reaction").record()
    menu = [None] + [dict(edits=[i, 0], span=80.0, axial=0.0, registration=0) for i in range(1, 16)]
    archive = {k: menu for k in ("S8-S8", "S8-S16", "S16-S16")}
    archive["S16-S8"] = physical.reverse(menu)
    key = physical.fingerprint(archive)
    choice = dict(model="sample", revision="example", archive=key, recommended="self_play")
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"toy")
    card = dict(
        format="assembly-library-v1",
        model="sample",
        revision="example",
        assembly_sha256="example",
        archive=archive,
        archive_sha256=key,
        choice=choice,
        files={"assembly.json": "example", "adapter_model.safetensors": digest(weights)},
        fields=list(space.FIELDS),
        scoring="conditional-product-v1",
        entries=16,
    )
    path = folder / "library.json"
    atomic_json(path, card)
    menus = [list(range(16))] * 2 + [[4], [3], [0]]
    model = SimpleNamespace(
        logits=lambda prompt: torch.arange(1000) / 100, codec=SimpleNamespace(single=int)
    )
    replay.record(
        model, "assembly", spec, "sample", replay.groups(menus), path, folder / "fields.json"
    )
    key_for = runpy.run_path("scripts/replay_examples.py")["recording_key"]
    copy = tmp_path / "library.json"
    copy.write_bytes(path.read_bytes())
    fields = folder / "fields.json"
    assert key_for(fields, "library", tmp_path) == digest(fields)
    copy.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="different library"):
        key_for(fields, "library", tmp_path)
    values = design.load(folder, spec, "sample", menus)
    assert len(values["ranked"]) == 16
    assert values["ranked"][0]["program"] == [15, 0, 4, 3, 0]
    with pytest.raises(ValueError, match="Reference"):
        design.load(folder, spec, "changed", menus)
    archive["S8-S16"][2]["edits"][0] = 45
    atomic_json(path, card)
    with pytest.raises(ValueError, match="metadata"):
        design.load(folder, spec, "sample", menus)
    with pytest.raises(ValueError):
        design.compose(spec, tmp_path / "unused", recorded=folder, budget=17)
