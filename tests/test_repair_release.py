"""Verify the numerical language, public adapters and both steps of each repair."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_repair_comparison import CODE, generations

from atompile.fetch import digest
from nanollm.rival import game, program, repair, session
from nanollm.workshop import adapter, assess, peft_check, publication, traces

TOKENS = [
    1302,
    7659,
    11950,
    11822,
    16680,
    14689,
    19538,
    19378,
    20145,
    24141,
    13522,
    17342,
    19267,
    27819,
    28207,
    27369,
    28653,
    30526,
    25749,
    32069,
    19164,
    21199,
    30652,
    34162,
    35367,
    32623,
    39084,
    39020,
    39139,
    42363,
    24628,
    31403,
    36733,
    24851,
    40850,
    40314,
    42681,
    41227,
    43225,
    34457,
    23311,
    37348,
    39660,
    31619,
    35132,
    42047,
    43795,
    44878,
    45404,
    45354,
    27707,
    39500,
    43083,
    41954,
    46664,
    40636,
    47485,
    45315,
    48524,
    47772,
    26669,
]


def inputs(tmp_path):
    rng = torch.Generator().manual_seed(919)
    paths = {}
    for name in adapter.PATHS:
        p = tmp_path / f"{name}.safetensors"
        w = {k: torch.randn(shape, generator=rng) * 0.01 for k, shape in adapter.shapes().items()}
        save_file(w, p)
        paths[name] = p
    root = tmp_path / "model"
    info = adapter.write(root, paths, TOKENS)
    origin = {k: digest(p) for k, p in paths.items()}
    return root, info, origin


def test_exact_output_rows(tmp_path):
    with pytest.raises(ValueError, match="token IDs"):
        adapter.architecture(TOKENS[::-1])
    root, info, origin = inputs(tmp_path)
    result = adapter.read(root, info, origin)
    assert result["sft"]["lm_head.B"].shape == (61, 64)
    assert torch.equal(
        result["league"]["lm_head.A"], load_file(tmp_path / "league.safetensors")["lm_head.A"]
    )
    assert info["grammar"]["legal"] == list(map(list, program.domains()))
    assert sum(t.numel() for t in result["league"].values()) == 851_776
    with pytest.raises(ValueError, match="compact"):
        adapter.read(root, info, dict(origin, league=origin["sft"]))
    path = root / "adapter_model.safetensors"
    damaged = {k: v.clone() for k, v in load_file(path).items()}
    damaged["base_model.model.lm_head.lora_B.weight"][0, 0] = 0.1
    save_file(damaged, path)
    with pytest.raises(ValueError, match="output rows"):
        adapter.read(root, info, origin)


def test_projection_operator(tmp_path):
    pytest.importorskip("peft")
    root, info, origin = inputs(tmp_path)
    factors = adapter.read(root, info, origin)
    for name, sub in adapter.PATHS.items():
        result = peft_check.compare(root / sub, factors[name], info)
        assert len(result) == 5 and result["lm_head"]["outputs"] == 201088
        assert max(v["max_error"] for v in result.values()) < 1e-6


def abort(*args):
    return dict(
        status="unseated",
        steps=0,
        reason="unit test",
        accurate=False,
        admissible=False,
        failed=["unseated"],
        utility=-1.0,
        credit=0.0,
    )


def model(_body):
    return dict(code=CODE, prompt_tokens=800, completion_tokens=6, vocabulary="9" * 64)


def test_recover_rejected_replies_and_blind_control(tmp_path, monkeypatch):
    assert session.configure() == game.settings()
    monkeypatch.setattr(game, "launch", abort)
    origin = {"adapter": "trial"}
    batch = [0, 1, 2]
    traces.verify_settings()
    with ThreadPoolExecutor(2) as pool:
        assess.repairs(tmp_path, batch, origin, pool, generations)
        repair.session(tmp_path, 0, pool, model)
    rows = list(traces.gpt(tmp_path, batch, origin))
    assert len(rows) == len(assess.names()) * len(batch)
    d = next(a for a in rows if a["agent"] == "league")
    history = traces.audit(json.loads(json.dumps(d)))
    assert history.choice == 0
    assert [v["build"][3] for v in history.entries()] == [0, -0.75, -1.5]
    assert d["replies"][1]["prompt"] != d["replies"][0]["prompt"]
    with pytest.raises(ValueError, match="Both attempts"):
        history.observation()
    with pytest.raises(ValueError, match="Both attempts"):
        history.append(CODE, simulate=abort)
    bad = copy.deepcopy(d)
    bad["session"]["choice"] = 2
    with pytest.raises(ValueError, match="winner"):
        traces.audit(bad)
    controls = {v["agent"]: v for v in traces.controls(tmp_path, 0)}
    assert set(controls) == set(repair.plan()["arms"])
    assert "No measurements" in controls["blind"]["replies"][0]["prompt"]
    assert "No measurements" not in controls["readings"]["replies"][0]["prompt"]
    controls["readings"]["replies"][0]["prompt"] = controls["blind"]["replies"][0]["prompt"]
    with pytest.raises(ValueError, match="observations"):
        traces.audit(controls["readings"])


def test_training_receipt():
    from nanollm.workshop import study

    history = [
        dict(
            epoch=i,
            validation=dict(examples=1152, nll=i + 0.1),
            train=dict(examples=2304),
            sha256=str(i),
        )
        for i in range(6)
    ]
    summary = dict(
        parameters=851_776,
        epochs=history,
        selected=history[1],
        rehearsal=False,
        protocol=study.PIN,
        updates=360,
    )
    origin = dict(sft="1", league="2", base=study.settings()["revision"])
    online = dict(
        protocol=study.PIN, rounds=[dict(index=i) for i in range(24)], launches=5760, adapter="2"
    )
    publication.verify_training(origin, summary, online)
    for change in (dict(rehearsal=True), dict(selected=history[0]), dict(updates=359)):
        with pytest.raises(ValueError, match="training"):
            publication.verify_training(origin, dict(summary, **change), online)


def test_live_entry_point_retains_the_measured_sequence():
    import importlib.util as util
    from pathlib import Path

    spec = util.spec_from_file_location("design_repair", Path("scripts/workshop/design.py"))
    entry = util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    state = json.loads(Path("reports/repair-example.json").read_bytes())["session"]
    first = session.Session.replay(state)
    it = iter(state["candidates"])

    def measure(b, s, m):
        row = next(it)
        assert b.program == row["build"] and s == first.installation and m == session.MODE
        return row["measurements"]

    def measured_reply(prompts, names):
        out = generations(prompts, names)
        code = next(codes)
        out["codes"] = [code]
        out["probabilities"] = [
            torch.nn.functional.one_hot(
                torch.tensor(program.Edit.parse(code).values), num_classes=61
            ).tolist()
        ]
        return out

    codes = iter(row["edit"] for row in state["candidates"][1:])
    result, log = entry.design(measure, measured_reply, "league", first.first, first.installation)
    assert result.record() == state
    assert log[0]["prompt"] != log[1]["prompt"]
