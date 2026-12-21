import json
from types import SimpleNamespace

import pytest
import torch

from nanollm.posttrain.inference import rank
from nanollm.replay import Recorded, groups, record
from nanollm.synthesis.design import predict


def sample(tmp_path, logits):
    meta = tmp_path / "model.json"
    meta.write_text(
        json.dumps(
            {
                "model": "example",
                "revision": "abc",
                "choice": {"recommended": "sft"},
                "files": {"adapter_model.safetensors": "abc"},
            }
        )
    )

    def scores(prompt):
        assert prompt == "the public brief"
        return logits

    model = SimpleNamespace(codec=SimpleNamespace(single=int), logits=scores)
    return model, meta


def test_round_trip_placement(tmp_path):
    logits = torch.tensor([-1.0, -0.1, -2.0, -10.0, 0.1, -0.1, 0.0])
    model, manifest = sample(tmp_path, logits)
    prompt, spec = "the public brief", {"a": 1}
    codes = ["005", "001", "000", "003"]
    path = tmp_path / "drive.json"
    record(model, "drive", spec, prompt, [codes], manifest, path)
    policy = Recorded.open(path, "drive", spec)
    expected = rank(logits, list(map(int, codes)), codes, 3)
    actual = policy.predict(prompt, codes, 3)
    assert actual["moves"] == expected["moves"]
    assert actual["probabilities"] == pytest.approx(expected["probabilities"])
    assert actual["legal_mass"] == pytest.approx(expected["legal_mass"])
    assert not actual["unconstrained_top_is_legal"]
    for label, request in [("bearing", spec), ("drive", {"a": 2})]:
        with pytest.raises(ValueError, match="different request"):
            Recorded.open(path, label, request)
    with pytest.raises(ValueError, match="measurement"):
        policy.predict(prompt + "!", codes)
    with pytest.raises(ValueError, match="choices"):
        policy.predict(prompt, codes[::-1])
    data = json.loads(path.read_bytes())
    data["observations"]["fields"][0]["mass"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed"):
        Recorded.open(path, "drive", spec)


def test_exact_assembly_rankings(tmp_path):
    logits = torch.randn(420, generator=torch.Generator().manual_seed(7))
    model, manifest = sample(tmp_path, logits)
    prompt, spec = "the public brief", {"window": {"pair": "S8-S16"}}
    choices = [list(range(n)) for n in (44, 44, 9, 7, 16)]
    path = tmp_path / "joint.json"
    record(model, "assembly", spec, prompt, groups(choices), manifest, path)
    policy = Recorded.open(path, "assembly", spec)
    assert policy.products(prompt, choices, 32) == predict(model, prompt, choices, 32)
    with pytest.raises(ValueError, match="choices"):
        policy.products(prompt, choices[::-1], 1)
    for field in policy.data["fields"]:
        field["top_is_legal"] = True
    with pytest.raises(ValueError, match="Inconsistent"):
        Recorded(policy.data, "assembly", spec)


def test_demo_checks_weights_and_selected_adapter(tmp_path):
    import runpy

    from atompile.fetch import digest

    key = runpy.run_path("scripts/replay_examples.py")["recording_key"]
    model, meta = sample(tmp_path, torch.tensor([0.2, 0.8, 0.0]))
    model_file = tmp_path / "designer.json"
    data = json.loads(meta.read_bytes())
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"fixture")
    data["files"][weights.name] = digest(weights)
    model_file.write_text(json.dumps(data))
    path = tmp_path / "drive.json"
    record(model, "drive", {}, "the public brief", [["000", "001"]], model_file, path)
    assert key(path, "drive", tmp_path) == digest(path)
    weights.write_bytes(b"mistaken copy")
    with pytest.raises(ValueError, match="Different adapter"):
        key(path, "drive", tmp_path)
    weights.write_bytes(b"fixture")
    data["choice"]["recommended"] = "self_play"
    model_file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Different adapter"):
        key(path, "drive", tmp_path)


def test_step_demo_checks_individual_energies_against_atompile(tmp_path):
    import runpy
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from atompile.fetch import atomic_json, digest
    from nanollm.local_axes import ACTIONS, STEPS
    from nanollm.replay import fingerprint

    verify = runpy.run_path("scripts/replay_examples.py")["verify_contact_records"]
    model = tmp_path / "model"
    doc = model / "designer.json"
    atomic_json(doc, dict(choice=dict(recommended="sft"), revision="example"))
    parquets, samples, rows, replies, observations = {}, [], [], [], []
    for key in ("h15558-2-damped", "h15558-2-opened", "h15703-2-damped", "h15703-2-opened"):
        sha = digest(Path("examples/contacts") / (key + ".xyz"))
        for center in range(32):
            uid = f"{key}-{center}"
            samples.append(dict(id=uid, source=key, source_rows=[center]))
            pred = dict(id=uid, choice="A", probability=[1, 0, 0, 0, 0, 0], legal_mass=0.9)
            replies.append(pred)
            energies = {}
            for s in STEPS:
                energies[str(s)] = [float(i) * s for i in range(6)]
                for i, answer in enumerate(ACTIONS):
                    for frame in ("file", "local"):
                        rows.append(
                            dict(
                                fragment=key,
                                center=center,
                                answer=answer,
                                frame=frame,
                                step_angstrom=s,
                                change_ev=float(i) * s,
                            )
                        )
            observations.append(dict(**pred, frame=sha, center=center, energy_ev=energies))
    for name, records in (("contact_steps", rows), ("contacts_local", samples)):
        p = tmp_path / f"data/{name}/diagnostic/{name}.parquet"
        p.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(records), p)
        parquets[p.relative_to(tmp_path).as_posix()] = dict(sha256=digest(p))
    atomic_json(tmp_path / "manifest.json", dict(files=parquets))
    inputs = dict(
        contacts_local=parquets["data/contacts_local/diagnostic/contacts_local.parquet"]["sha256"]
    )
    atomic_json(tmp_path / "provenance/steps/questions.json", inputs)
    atomic_json(tmp_path / "predictions.json", replies)
    predictions = digest(tmp_path / "predictions.json")
    atomic_json(
        model / "test.json",
        dict(results=dict(contacts_local=dict(sft=dict(predictions=predictions)))),
    )
    recording = tmp_path / "moves.json"
    data = dict(
        format="local-contact-v1",
        policy="sft",
        revision="example",
        predictions=predictions,
        adapter_sha256=digest(doc),
        inputs=inputs,
        responses=observations,
    )

    def write():
        atomic_json(recording, dict(data=data, sha256=fingerprint(data)))

    write()
    assert verify(tmp_path, model, recording) == digest(recording)
    observations[-1]["energy_ev"][str(STEPS[0])][-1] += 0.01
    write()
    with pytest.raises(ValueError, match="energy"):
        verify(tmp_path, model, recording)
    observations[-1]["energy_ev"][str(STEPS[0])][-1] = 5.0 * STEPS[0]
    observations[-1]["legal_mass"] = 0.02
    write()
    with pytest.raises(ValueError, match="Predictions"):
        verify(tmp_path, model, recording)
