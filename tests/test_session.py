"""Check that task changes restore every adapter tensor and leave the backbone untouched."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_decoder import tiny

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import inference
from nanollm.posttrain.adapter import SparseLoRA
from nanollm.posttrain.backbone import metadata
from nanollm.posttrain.decoder import Decoder, LoRAConfig
from nanollm.session import FOLDERS, DesignSession

ACTIONS = ("001", "123", "A", "B", "C")
TOKENS = [1, 3, 8, 14, 45]


class Codec:
    def __init__(self, name):
        assert name == "gpt-oss"

    def single(self, k):
        return TOKENS[ACTIONS.index(k)]

    def prompt(self, prompt):
        return [1, 7, 2, 11, 12, 13] if prompt == "one" else [1, 7, 2, 11, 9]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    torch.manual_seed(1031)
    original = tiny("gpt-oss")
    calls = []

    def open_one(name):
        calls.append(name)
        return copy.deepcopy(original)

    monkeypatch.setattr(inference, "load", open_one)
    monkeypatch.setattr(inference, "Encoding", Codec)
    monkeypatch.setattr(inference, "ACTIONS", ACTIONS)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *_: None)
    spec = LoRAConfig(2, 3, 6)
    head = SparseLoRA(original.width, 4, original.softcap, outputs=len(TOKENS))
    decoder = Decoder(copy.deepcopy(original), spec, head, torch.tensor(TOKENS))
    for i, role in enumerate(("placement", "force", "revision", "assembly", "commission")):
        folder = tmp_path / FOLDERS[role]
        with torch.no_grad():
            for parameter in decoder.trained():
                parameter.normal_(std=0.03)
        decoder.export(folder)
        src = metadata("gpt-oss")
        choice = dict(
            model="gpt-oss",
            revision=src["revision"],
            alternatives={"sft": {"sha256": str(i) * 64}},
            recommended="sft",
        )
        info = dict(
            model="gpt-oss",
            revision=src["revision"],
            choice=choice,
            attention=asdict(spec),
            token_ids=TOKENS,
            prompt_template="example",
            files={
                k: digest(folder / k) for k in ("adapter_config.json", "adapter_model.safetensors")
            },
        )
        if role == "assembly":
            choice.update(origin="0" * 64)
            info.update(format="assembly-v1")
        if role == "commission":
            choice.update(source="0" * 64, format="commission-v1")
        if role in ("force", "revision"):
            choice.update(
                source="0" * 64, format="local-force-v1" if role == "force" else "drive-revision-v1"
            )
        atomic_json(folder / ("assembly.json" if role == "assembly" else "designer.json"), info)
    return tmp_path, calls


def test_alternating_policies_reproduce_independent_models(setup):
    folder, calls = setup
    solo = {}
    for role in ("placement", "force", "revision", "assembly", "commission"):
        reader = inference.Designer.open(folder / FOLDERS[role], assembly=role == "assembly")
        solo[role] = reader.logits("one")
    assert all(not torch.equal(a, b) for i, a in solo.items() for j, b in solo.items() if i != j)
    calls.clear()
    with DesignSession(folder) as session:
        handles = {k: session[k] for k in solo}
        for name in [*handles, *reversed(handles), "force", "placement", "force"]:
            policy = handles[name]
            torch.testing.assert_close(policy.logits("one"), solo[name], atol=0, rtol=0)
            expected = inference.rank(solo[name], TOKENS, ACTIONS, 3)
            assert policy.predict("one", ACTIONS, 3) == expected
        assert calls == ["gpt-oss"]
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="thread"):
            pool.submit(handles["force"].logits, "two").result()
        with pytest.raises(KeyError):
            session["unknown"]
    session.close()
    with pytest.raises(RuntimeError, match="Closed"):
        handles["placement"].predict("one", ACTIONS)


@pytest.mark.parametrize(
    "corruption", ["role", "source", "digest", "attention", "tokenizer", "weight", "outside"]
)
def test_incompatible_checkpoint_rejected_before_switch(setup, corruption):
    root, _ = setup
    path = root / FOLDERS["force"] / "designer.json"
    info = json.loads(path.read_bytes())
    if corruption == "role":
        info["choice"]["format"] = "drive-revision-v1"
    elif corruption == "source":
        info["choice"]["source"] = "123"
    elif corruption == "digest":
        info["files"]["adapter_config.json"] = "123"
    elif corruption == "tokenizer":
        info["token_ids"].reverse()
    elif corruption == "attention":
        info["attention"]["rank"] += 1
    else:
        weights = path.with_name("adapter_model.safetensors")
        data = {k: v.clone() for k, v in load_file(weights).items()}
        if corruption == "weight":
            data["base_model.model.lm_head.lora_A.weight"][0, 0] = float("nan")
        else:
            data["base_model.model.lm_head.lora_B.weight"][0, 0] = 0.3
        save_file(data, weights)
        info["files"][weights.name] = digest(weights)
    atomic_json(path, info)
    with DesignSession(root) as session:
        placement = session["placement"]
        before = placement.logits("one")
        with pytest.raises(ValueError):
            session["force"]
        torch.testing.assert_close(placement.logits("one"), before, atol=0, rtol=0)


def test_recovery_after_copy_interrupted(setup, monkeypatch):
    root, _ = setup
    with DesignSession(root) as session:
        parent = session["placement"]
        original = parent.logits("one")
        model = session._ready()
        restore = model.decoder.restore

        def interrupt(weights):
            restore(weights)
            raise RuntimeError("synthetic interruption")

        monkeypatch.setattr(model.decoder, "restore", interrupt)
        with pytest.raises(RuntimeError, match="interruption"):
            session["assembly"].logits("one")
        monkeypatch.setattr(model.decoder, "restore", restore)
        torch.testing.assert_close(parent.logits("one"), original, atol=0, rtol=0)


def test_recorded_session_probabilities_and_menus():
    import runpy

    from nanollm.posttrain import interoperability

    compare = runpy.run_path("scripts/check_session.py")["check_fields"]
    state = torch.arange(50, dtype=torch.float32) / 10
    obs = dict(
        fields=["moves"], menus=[list(ACTIONS)], allowed_token_ids=[TOKENS], input_ids=[1, 2, 3]
    )
    report = dict(vocabulary=len(state), **interoperability.summarize(obs, state, state))
    assert compare(obs, report, state) == (["C"], 0.0)
    other = state.clone()
    other[1] += 0.1
    with pytest.raises(ValueError, match="probabilities"):
        compare(obs, report, other)
    with pytest.raises(ValueError, match="ranking"):
        compare(obs, report, -state)
    with pytest.raises(ValueError, match="example"):
        compare({**obs, "input_ids": [1, 2]}, report, state)


def test_site_handle_uses_local_coordinates_and_original_file_axes(monkeypatch):
    from pathlib import Path

    import numpy as np

    from nanollm.directions.move import describe

    class Fixed:
        def predict(self, prompt, actions, keep):
            return dict(moves=[actions[1]], probabilities=[0.5], legal_mass=0.99)

    roles = []

    def fake(self, key):
        roles.append(key)
        return Fixed()

    monkeypatch.setattr(DesignSession, "__getitem__", fake)
    model = object.__new__(DesignSession)
    path = Path("examples/contacts/h15558-2-damped.xyz")
    reply = model.direction(path, 28)
    _, _, axes, _ = describe(path, 28, "PBE-D3(BJ)/def2-SVP")
    assert roles == ["force"]
    np.testing.assert_allclose(reply["unit_vector"], axes.moves[1])
    assert np.linalg.norm(reply["unit_vector"]) == pytest.approx(1)


def test_recorded_spark_switches_match_all_seven_standalone_readers():
    from pathlib import Path

    from nanollm import replay
    from nanollm.transmission import commission, commission_design

    def read(name):
        return json.loads(Path(name).read_bytes())

    report = read("reports/session.json")
    roles = list(FOLDERS)
    assert report["version"] == "designer-session-v1"
    assert set(report["policies"]) == set(roles)
    order = roles + list(reversed(roles[:-1])) + [roles[-1], "placement"]
    assert [c["role"] for c in report["checks"]] == order
    for role, info in report["policies"].items():
        path = Path(f"reports/reader-{role}.json")
        receipt = read(path)
        assert digest(path) == info["forward"]
        assert receipt["weights"]["adapter_model.safetensors"] == info["weights"]
        winners = (
            receipt["joint"]["native"]["codes"]
            if "joint" in receipt
            else [field["native"]["moves"][0] for field in receipt["fields"]]
        )
        for check in report["checks"]:
            if check["role"] == role:
                assert check["winners"] == winners
                assert check["max_probability_difference"] == check["max_logit_change"] == 0
    demos = report["demonstrations"]
    assert demos["revision"]["moves"][0] == demos["opening"]
    for key, extension in (("coordinates", "xyz"), ("bonds", "mol")):
        assert demos["assembly"][key] == digest(Path(f"examples/assembly/adjusted.{extension}"))
        assert demos["motor"][key] == demos["library"][key]

    request = commission_design.installation(read("examples/commission/motor.json"))
    saved = replay.Recorded.open(
        Path("examples/commission/prediction.json"), "drive", commission_design.brief(request)
    )
    assert saved.data["weights_sha256"] == report["policies"]["commission"]["weights"]
    code = saved.predict(saved.data["prompt"], commission.CODES)["moves"][0]
    assert demos["commission"] == dict(
        code=code, program=commission.program(commission.plan(), request, code)
    )
