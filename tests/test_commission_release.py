"""A complete CPU-only PEFT audit with miniature weights and fictitious scores."""

from dataclasses import asdict
from shutil import copyfile

import pytest
import torch

from atompile.fetch import atomic_json, digest

pytest.importorskip("peft")
from test_decoder import tiny  # noqa: E402

from nanollm.posttrain import interoperability
from nanollm.posttrain import publication as pub  # noqa: E402
from nanollm.posttrain.adapter import SparseLoRA  # noqa: E402
from nanollm.posttrain.decoder import Decoder, LoRAConfig  # noqa: E402
from nanollm.transmission import commission_release as export  # noqa: E402


def test_model_card_and_per_factor_selection(tmp_path):
    model = tiny("gpt-oss")
    ids = torch.arange(18)
    policy = Decoder(model, LoRAConfig(2, 3, 6), SparseLoRA(model.width, 4, 0.0, outputs=18), ids)
    root = tmp_path / "x"
    policy.export(root)
    training = root / export.TRAIN
    training.mkdir()
    path = training / "selected.safetensors"
    policy.checkpoint(path)
    h = digest(path)
    base = model.body.config.to_dict()
    atomic_json(root / export.BASE / "config.json", base)
    copyfile(export.study.PLAN, training / "commission.json")
    copyfile(export.EXAMPLE, root / "motor.json")
    ranking = dict(parent="parent", supervised="sft-3", self_play="rl-7", recommended="rl-7")
    labels = ["parent", *[f"sft-{i}" for i in range(1, 7)], *[f"rl-{i}" for i in range(1, 9)]]
    history = [
        dict(name=k, checkpoint=h, utility=0.2 if k == "rl-7" else 0.1 if k == "sft-3" else 0.0)
        for k in labels
    ]
    proof = dict(
        history=history, parent="parent", choice=ranking, cache=dict(comparison=[0.0] * 20)
    )
    atomic_json(training / "fit.json", proof)
    fit = digest(training / "fit.json")
    config = pub.load(root / pub.CONFIG)
    choice = dict(
        parent="parent",
        recommended="rl-7",
        fit=fit,
        policies=ranking,
        format="commission-v1",
        plan=export.study.LOCK,
        alternatives={r["name"]: dict(sha256=h, validation=r["utility"]) for r in history},
    )
    atomic_json(training / "locked.json", choice)
    files = {k: digest(root / k) for k in (pub.CONFIG, pub.WEIGHTS)}
    info = dict(
        choice=choice,
        files=files,
        model="gpt-oss",
        revision=config["revision"],
        attention=asdict(policy.spec),
        token_ids=ids.tolist(),
    )
    atomic_json(root / "designer.json", info)
    meta = digest(root / "designer.json")
    sample = dict(
        input_ids=[1, 2],
        menus=[list(export.study.CODES)],
        fields=["adjustment"],
        allowed_token_ids=[ids.tolist()],
    )
    atomic_json(root / "example.json", sample)
    atomic_json(
        training / "sealed.json",
        dict(choice=ranking, designer=meta, fit=fit, predictions=dict(recommended=["000"] * 64)),
    )
    plan = export.study.plan()
    forward = dict(
        version="adapter-forward-v1",
        weights=files,
        selected="rl-7",
        revision=info["revision"],
        sealed_action="000",
        replayed_action="000",
        agrees_with_seal=True,
        program=export.study.program(plan, pub.load(root / "motor.json"), "000"),
        vocabulary=113,
        **interoperability.summarize(sample, torch.zeros(113), torch.zeros(113)),
    )
    atomic_json(root / "forward.json", forward)
    scores = {k: dict(mean_credit=0.4, passes=32) for k in (*ranking, "control", "fixed")}
    report = dict(
        plan=plan,
        fitting=dict(duels=12288),
        fit=fit,
        choice=ranking,
        designer=meta,
        primary=dict(interval=[-0.1, 0.07], difference=-0.02),
        by_mode=dict(warm=dict(policies=scores)),
    )
    atomic_json(root / "test.json", report)
    audit = dict(
        task="commission",
        base=config["base_model_name_or_path"],
        revision=info["revision"],
        choice=choice,
        training=report["fitting"],
        comparison=pub.audit_factors(root, path, base, info),
        selected_sha256=h,
        test_sha256=digest(root / "test.json"),
        forward_sha256=digest(root / "forward.json"),
    )
    atomic_json(root / "audit.json", audit)
    body = export.card(audit, report, forward)
    assert "rl-7" in body and "{{" not in body
    (root / "README.md").write_text(body)
    atomic_json(
        root / "manifest.json", dict(format="nanollm-lora-v1", files=pub.snapshot_files(root))
    )
    assert pub.verify(root)["task"] == "commission"
    atomic_json(root / "motor.json", {})
    atomic_json(
        root / "manifest.json", dict(format="nanollm-lora-v1", files=pub.snapshot_files(root))
    )
    with pytest.raises(ValueError, match="selection"):
        pub.verify(root)
