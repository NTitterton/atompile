"""Private export checks with a miniature native transformer and synthetic receipts."""

import hashlib
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import load_file, save_file

from atompile.fetch import atomic_json, digest

pytest.importorskip("peft")
from test_decoder import tiny  # noqa: E402

from nanollm.posttrain import publication as pub  # noqa: E402
from nanollm.posttrain.adapter import SparseLoRA  # noqa: E402
from nanollm.posttrain.decoder import Decoder, LoRAConfig  # noqa: E402


def exported(tmp_path):
    torch.manual_seed(15)
    model = tiny("gpt-oss")
    ids = torch.tensor([1, 5, 9, 11, 23])
    head = SparseLoRA(model.width, 4, model.softcap, outputs=len(ids), scale=1.8)
    decoder = Decoder(model, LoRAConfig(2, 3, 6), head, ids)
    with torch.no_grad():
        for x in decoder.trained():
            x.copy_(torch.randn_like(x) * 0.03)
    artifact = tmp_path / "export"
    decoder.export(artifact)
    return (
        decoder,
        model.body.config.to_dict(),
        artifact,
        dict(
            attention=asdict(decoder.spec),
            token_ids=ids.tolist(),
            files={k: digest(artifact / k) for k in (pub.CONFIG, pub.WEIGHTS)},
        ),
    )


def test_adapter_matches_each_factor(tmp_path):
    decoder, base, artifact, info = exported(tmp_path)
    epoch = tmp_path / "saved.safetensors"
    decoder.checkpoint(epoch)
    stats = pub.audit_factors(artifact, epoch, base, info)
    assert stats["factors"] == 18 and stats["action_rows"] == 5
    assert stats["stored_values"] - stats["trainable_values"] == (113 - 5) * 4
    assert stats["trainable_values"] == sum(p.numel() for p in decoder.trained())
    packed = load_file(artifact / pub.WEIGHTS)
    output = packed["base_model.model.lm_head.lora_B.weight"]
    output[0, 1] = 1
    save_file(packed, artifact / pub.WEIGHTS)
    with pytest.raises(ValueError, match="vocabulary"):
        pub.audit_factors(artifact, epoch, base, info)
    output[0, 1] = 0
    packed["base_model.model.lm_head.lora_A.weight"][1, 1] += 0.01
    save_file(packed, artifact / pub.WEIGHTS)
    with pytest.raises(ValueError, match="Output factor"):
        pub.audit_factors(artifact, epoch, base, info)
    cfg = pub.load(artifact / pub.CONFIG)
    cfg["target_modules"] = ".*"
    atomic_json(artifact / pub.CONFIG, cfg)
    with pytest.raises(ValueError, match="PEFT"):
        pub.audit_factors(artifact, epoch, base, info)


def receipts(run, decoder, revision):
    curves = {}
    for phase in ("sft", "rl"):
        sub = run / phase
        sub.mkdir(parents=True)
        src = "seed" if phase == "sft" else digest(run / "sft/best.safetensors")
        atomic_json(sub / "recipe.json", dict(origin=src))
        curve = []
        for i in [0, 1]:
            path = sub / f"epoch-{i}.safetensors"
            decoder.checkpoint(path)
            score = 0.2 * i + (0.4 if phase == "rl" else 0)
            curve.append(dict(epoch=i, validation=dict(score=score), sha256=digest(path)))
        atomic_json(sub / "curve.json", curve)
        (sub / "best.safetensors").write_bytes(path.read_bytes())
        curves[phase] = curve
        atomic_json(
            sub / "result.json",
            dict(
                model="gpt-oss",
                phase=phase,
                recipe=digest(sub / "recipe.json"),
                parameters=sum(p.numel() for p in decoder.trained()),
                history_sha256=digest(sub / "curve.json"),
                best=curve[1],
                epochs=1,
                updates=1,
                train_seconds=2.0,
                tokens=127,
                duels=13,
                cloud_usd=0,
                peak_allocated_gb=0.0,
            ),
        )
    chosen, options = pub.choose(curves["sft"], curves["rl"])
    choice = dict(
        model="gpt-oss",
        revision=revision,
        alternatives=options,
        recommended=chosen,
        projection_sft="seed",
        origin="seed",
        training={k: digest(run / k / "result.json") for k in curves},
    )
    atomic_json(run / "locked.json", choice)
    return choice


def fake_parent(root, cfg, info, monkeypatch):
    src = pub.metadata("gpt-oss")
    atomic_json(root / "config.json", cfg)
    for k in ("tokenizer.json", "LICENSE", "USAGE_POLICY"):
        (root / k).write_text("example")
    src["files"] = {
        k: dict(
            bytes=(root / k).stat().st_size,
            checksum="sha256:" + hashlib.sha256((root / k).read_bytes()).hexdigest(),
        )
        for k in ("config.json", "tokenizer.json", "LICENSE", "USAGE_POLICY")
    }
    monkeypatch.setattr(pub, "checkpoint", lambda name, weights: root)
    monkeypatch.setattr(pub, "metadata", lambda model: src)

    class Encoding:
        def __init__(self, name):
            self.name = name

        def render(self, prompt):
            return prompt

        def single(self, k):
            return info["token_ids"][pub.ACTIONS.index(k)]

    def sample(assembly, *_):
        n = 5 if assembly else 1
        return dict(
            input_ids=[3, 4],
            fields=list(range(n)),
            menus=[["a", "b"]] * n,
            allowed_token_ids=[[1, 5]] * n,
        )

    monkeypatch.setattr(pub, "ACTIONS", tuple("abcde"))
    monkeypatch.setattr(pub, "Encoding", Encoding)
    monkeypatch.setattr(pub, "proposal_example", sample)
    return src


@pytest.mark.parametrize("assembly", [True, False])
def test_snapshot_with_local_hub_reader(tmp_path, monkeypatch, assembly):
    decoder, cfg, artifact, info = exported(tmp_path)
    src = fake_parent(tmp_path, cfg, info, monkeypatch)
    run = tmp_path / "run"
    decision = receipts(run, decoder, src["revision"])
    info.update(
        model=decision["model"],
        revision=decision["revision"],
        choice=decision,
        prompt_template="{{prompt}}",
    )
    meta = "assembly.json" if assembly else "designer.json"
    atomic_json(artifact / meta, info)
    folder = run / "test"
    folder.mkdir()
    if assembly:
        atomic_json(folder / "recipe.json", dict(choice=decision))
        entries = (
            "center",
            "uniform",
            "initial",
            "supervised",
            "self_play",
            "supervised_uncut",
            "self_play_uncut",
        )
        results = {
            k: dict(score=0.2, count=1, conditions=4, pass_count=3, all_pass=0) for k in entries
        }
        atomic_json(
            folder / "results.json",
            dict(
                recipe=digest(folder / "recipe.json"),
                choice=decision,
                requests=1,
                results=results,
                adapter={**info["files"], meta: digest(artifact / meta)},
            ),
        )
    else:
        results = {}
        for k in ("projection_sft", "projection_rl", "pretrained", "supervised", "self_play"):
            p = folder / (k + ".json")
            atomic_json(p, [])
            results[k] = dict(
                score=0.3,
                components=dict(drive=0.3, gear=0.3, bearing=0.3, science=0.3),
                predictions_sha256=digest(p),
            )
        atomic_json(
            folder / "result.json",
            dict(selection=decision, count=4, results=results, adapter=info["files"]),
        )
    dest = tmp_path / "candidate"
    from nanollm.posttrain.interoperability import summarize

    x = torch.arange(113)
    test_sample = pub.proposal_example(assembly)
    forward = dict(
        version="adapter-forward-v1",
        weights=info["files"],
        selected=decision["recommended"],
        revision=decision["revision"],
        vocabulary=113,
        **summarize(test_sample, x, x),
    )
    atomic_json(tmp_path / "forward.json", forward)
    report = pub.package(
        artifact,
        run,
        dest,
        assembly=assembly,
        forward=tmp_path / "forward.json" if assembly else None,
    )
    if assembly:
        assert "paired predictions" in (dest / "README.md").read_text()
        with pytest.raises(ValueError, match="Forward check"):
            pub.validate_forward(
                pub.load(dest / "audit.json"), info, test_sample, {**forward, "vocabulary": 999}
            )
    assert report["files"] >= 16 and pub.verify(dest) == report
    assert "{{" not in (dest / "README.md").read_text()
    with pytest.raises(FileExistsError):
        pub.package(artifact, run, dest, assembly=assembly)
    (dest / "example.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        pub.verify(dest)
    (run / "rl/epoch-1.safetensors").write_bytes(b"broken")
    with pytest.raises(ValueError, match="epoch weights"):
        pub.audit(artifact, run, assembly)


def test_single_checkpoint_dual_reader(tmp_path):
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    from nanollm.posttrain.interoperability import compare

    template = tiny("gpt-oss")
    base = GptOssForCausalLM(template.body.config).eval()
    _, _, folder, info = exported(tmp_path)
    info.update(model="gpt-oss", choice=dict(recommended="self_play"), revision="test")
    sample = dict(
        fields=["A", "B"],
        menus=[["a", "b"], ["c", "d", "e"]],
        allowed_token_ids=[[1, 5], [9, 11, 23]],
        input_ids=[4, 1, 8],
        prompt="abcd",
    )

    class Codec:
        def prompt(self, prompt):
            return sample["input_ids"]

        def single(self, k):
            return info["token_ids"]["abcde".index(k)]

    result = compare(base, folder, info, sample, Codec())
    assert result["vocabulary"] == 113 and result["same_greedy_action"]
    assert result["last_hidden_max_absolute_difference"] < 1e-5
    assert result["maximum_absolute_logit_difference"] < 1e-5
    assert max(i["total_variation"] for i in result["fields"]) < 1e-5


def test_force_adapter_snapshot_tracks_distinct_parent(tmp_path, monkeypatch):
    decoder, cfg, artifact, info = exported(tmp_path)
    src = fake_parent(tmp_path, cfg, info, monkeypatch)
    run = tmp_path / "direction"
    choice = receipts(run / "gpt-oss", decoder, src["revision"])
    choice.update(source="seed", format="local-force-v1")
    atomic_json(run / "locked.json", choice)
    info.update(
        model=choice["model"],
        revision=choice["revision"],
        choice=choice,
        prompt_template="{{prompt}}",
    )
    atomic_json(artifact / "designer.json", info)
    results = {}
    for name in ("local", "cartesian", "contacts_file", "contacts_local"):
        models = ["placement", "pretrained"]
        if name.endswith("local"):
            models.extend(["supervised", "self_play"])
        results[name] = {}
        for key in models:
            p = run / "test" / name / (key + ".json")
            atomic_json(p, [])
            results[name][key] = dict(
                predictions=digest(p),
                summary=dict(rows=1, accuracy=0.25, alignment=0.1, downhill=0.4),
            )
    atomic_json(
        run / "test/result.json", dict(selection=choice, results=results, adapter=info["files"])
    )
    dest = tmp_path / "force"
    assert pub.package(artifact, run, dest)["task"] == "force"
    text = (dest / "README.md").read_text()
    assert "nanollm step" in text and "Alignment" in text
    atomic_json(run / "test/local/self_play.json", [{}])
    with pytest.raises(ValueError, match="force predictions"):
        pub.audit(artifact, run, False)


@pytest.mark.parametrize("task", ("library", "motor"))
def test_library_snapshot_rechecks_projection_and_joint_card(tmp_path, monkeypatch, task):
    from nanollm.library import physical, powered
    from nanollm.synthesis import space

    decoder, cfg, artifact, info = exported(tmp_path)
    src = fake_parent(tmp_path, cfg, info, monkeypatch)
    run = tmp_path / "run"
    choice = receipts(run, decoder, src["revision"])
    menu = [None] + [
        dict(edits=[i // 4, i % 4], span=80.0, axial=0.0, registration=0) for i in range(1, 16)
    ]
    archive = {k: menu for k in ("S8-S8", "S16-S16", "S8-S16")}
    archive["S16-S8"] = physical.reverse(menu)
    choice.update(archive=physical.fingerprint(archive), contests=dict(duels=13))
    if task == "motor":
        choice["tables"] = {"plan": digest(powered.PLAN)}
    atomic_json(run / "locked.json", choice)
    info.update(
        model=choice["model"],
        revision=choice["revision"],
        choice=choice,
        prompt_template="{{prompt}}",
        fields=list(space.FIELDS),
    )
    atomic_json(artifact / "assembly.json", info)
    files = dict(info["files"], **{"assembly.json": digest(artifact / "assembly.json")})
    card = dict(
        format="assembly-library-v1",
        scoring="conditional-product-v1",
        fields=list(space.FIELDS),
        entries=16,
        archive=archive,
        archive_sha256=choice["archive"],
        choice=choice,
        model=choice["model"],
        revision=choice["revision"],
        files=files,
        assembly_sha256=files["assembly.json"],
    )
    atomic_json(artifact / "library.json", card)
    laws = run / "test/protocol.json"
    atomic_json(laws, dict(choice=choice))
    files["library.json"] = digest(artifact / "library.json")
    data = dict(
        methods=dict(recommended=dict(score=0.2, pass_count=10, all_pass=0)),
        comparisons={
            "recommended-restricted": dict(score=dict(difference=-0.01, interval=[-0.03, 0.01]))
        },
    )
    atomic_json(
        run / "test/results.json",
        dict(
            familiar=dict(**data, requests=96, conditions=384),
            reversed=dict(**data, requests=32, conditions=128),
            choice=choice,
            protocol=digest(laws),
            version=card["format"],
            training=dict(rl=dict(duels=13)),
            adapter=files,
        ),
    )

    if task == "motor":
        from nanollm.library import motor_analysis

        monkeypatch.setattr(powered, "REPORT", tmp_path / "paired.json")
        plan = pub.load(powered.PLAN)
        records = {}
        for role in (*powered.TRAIN, *powered.TEST):
            path = run / role / "frozen.json"
            atomic_json(path, dict(role=role))
            records[role] = dict(receipt=digest(path))
        actions = list(range(128))
        path = run / "predictions.json"
        atomic_json(
            path,
            dict(
                plan=digest(powered.PLAN),
                choice=choice,
                adapter=files,
                decisions=actions,
                sha256=physical.fingerprint(actions),
            ),
        )
        contrast = dict(difference=0, interval=[0.0, 0.0])

        def scores(n):
            return dict(
                overall={
                    key: dict(windows=n, conditions=n * 4, passes=2 * n, panels=1, credit=0.3)
                    for key in (*motor_analysis.ACTIONS, "uniform", "oracle")
                }
            )

        test = dict(
            version=plan["version"],
            plan=plan,
            choice=choice,
            adapter=files,
            forecasts=digest(path),
            physical=records,
            training=dict(rl=dict(duels=13)),
            results=dict(
                primary=contrast,
                familiar=dict(
                    **scores(96), paired=dict(powered_vs_prescribed=dict(credit=contrast))
                ),
                by_mesh={"S16-S8": scores(32)},
            ),
        )
        atomic_json(powered.REPORT, test)

    def example(*args):
        fields = [[0, 1, 2, 3], [0, 1, 2, 3], [4], [3], [0]]
        return dict(
            input=space.Request(space.Window("S8-S16", 80, 0, 810, 40), 8, "delivery").record(),
            input_ids=[2, 3],
            fields=list(space.FIELDS),
            menus=[[f"{j}{k:02d}" for k in col] for j, col in enumerate(fields)],
            allowed_token_ids=[info["token_ids"][: len(c)] for c in fields],
        )

    monkeypatch.setattr(pub, "proposal_example", example)
    dest = tmp_path / "packed"
    result = pub.package(artifact, run, dest, assembly=True)
    assert result["task"] == task and pub.verify(dest) == result
    if task == "motor":
        assert "constant torque" in (dest / "README.md").read_text()
        atomic_json(run / "predictions.json", dict(pub.load(run / "predictions.json"), plan="bad"))
        with pytest.raises(ValueError, match="motor plan"):
            pub.package(artifact, run, tmp_path / "bad", assembly=True)
    assert len(pub.load(dest / "programs.json")["codes"]) == 16
    assert "nanollm compose" in (dest / "README.md").read_text()
    atomic_json(dest / "programs.json", {})
    atomic_json(
        dest / "manifest.json", dict(format="nanollm-lora-v1", files=pub.snapshot_files(dest))
    )
    with pytest.raises(ValueError, match="library"):
        pub.verify(dest, reader=False)


def test_readout_agreement_on_complete_programs():
    from nanollm.posttrain import interoperability as audit

    fields = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    sample = {"allowed_token_ids": fields}
    # Four binary choices, with the fifth constrained by the parity of the first four.
    indices = [[*(i >> j & 1 for j in range(4)), i.bit_count() % 2] for i in range(16)]
    menu = dict(
        indices=indices, codes=[[f"{j}{v:02d}" for j, v in enumerate(row)] for row in indices]
    )
    left = torch.arange(10).float()
    right = left.clone()
    right[2] = 7
    actual = audit.joint_report(sample, left, right, menu)
    audit.check_joint(menu, actual)
    assert not actual["same_top_one"] and actual["total_variation"] > 0
    assert actual["native"]["codes"] == menu["codes"][13]
    import copy

    for name, bad in [("probabilities", [0.2] * 16), ("index", 3), ("codes", [])]:
        modified = copy.deepcopy(actual)
        modified["native"][name] = bad
        with pytest.raises(ValueError, match="joint"):
            audit.check_joint(menu, modified)
