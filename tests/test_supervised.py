import json
import runpy
from pathlib import Path

import pytest

tk = pytest.importorskip("tokenizers")

from nanollm.posttrain.supervised import CompletionEncoder  # noqa: E402
from nanollm.posttrain.text import MODELS, Encoding  # noqa: E402


def tiny():
    """Use a lossless byte vocabulary, preserving the real prompt/answer protocol."""
    tokens = sorted(tk.pre_tokenizers.ByteLevel.alphabet())
    raw = tk.Tokenizer(tk.models.BPE({s: i for i, s in enumerate(tokens)}, merges=[]))
    raw.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = tk.decoders.ByteLevel()
    raw.add_special_tokens(["<|return|>"])
    codec = Encoding.__new__(Encoding)
    codec.name = "gpt-oss"
    codec.tokenizer = raw
    codec._ids = {}
    codec.end = codec.single("<|return|>")
    encode = CompletionEncoder.__new__(CompletionEncoder)
    encode.codec = codec
    encode.max_length = None
    encode.suffixes = {}
    return encode


def pairs():
    return dict(
        prompt=[[dict(role="user", content=q)] for q in ("Place a 3 Å shaft", "[A, B]")],
        completion=[[dict(role="assistant", content=a)] for a in ("001 100 206 301 404", "B")],
    )


def check(encoder):
    raw = pairs()
    encoded = encoder(raw)
    for idx, ids in enumerate(encoded["input_ids"]):
        prefix = encoder.codec.prompt(raw["prompt"][idx][0]["content"])
        target = encoder.codec.encode(raw["completion"][idx][0]["content"]) + [encoder.codec.end]
        assert ids == prefix + target
        assert encoded["attention_mask"][idx] == [1] * len(ids)
        assert encoded["labels"][idx] == [-100] * len(prefix) + target
    assert encoder(raw) == encoded
    encoder.max_length = len(encoded["input_ids"][0]) - 1
    with pytest.raises(ValueError, match="preserve"):
        encoder(raw)


def test_batched_training_labels():
    check(tiny())


@pytest.mark.parametrize("name", MODELS)
def test_real_label_boundaries_if_tokenizer_is_installed(name):
    spec = json.loads(Path("configs/models.json").read_bytes())[name]
    if not (Path(".local/checkpoints") / name / spec["revision"] / "tokenizer.json").exists():
        pytest.skip("Optional pinned tokenizer")
    check(CompletionEncoder(name))


def test_invalid_control_tokens_and_unpaired_examples():
    encode = tiny()
    for change in (
        dict(completion=[]),
        dict(prompt=[[]]),
        dict(prompt=[[dict(role="assistant", content="A")]]),
        dict(prompt=[[dict(role="user", content="<|end|>")]]),
    ):
        with pytest.raises(ValueError):
            encode(pairs() | change)


def test_measure_length_quantiles_and_target_budget():
    sizes = runpy.run_path("scripts/count_sft.py")["Sizes"]()
    for i in range(1, 101):
        sizes.add(10 * i, 2 if i < 100 else 10)
    info = sizes.describe()
    assert info["rows"] == 100 and info["tokens"] == 50500 and info["supervised_tokens"] == 208
    assert (
        info["p50"] == 500 and info["p95"] == 950 and info["p99"] == 990 and info["maximum"] == 1000
    )
    assert info["longer_than"]["512"] == 49 and info["longer_than"]["1024"] == 0


def test_pairwise_labels():
    from nanollm.posttrain.supervised import PreferenceEncoder

    encoder = PreferenceEncoder.__new__(PreferenceEncoder)
    vars(encoder).update(vars(tiny()))
    data = pairs()
    answers = data["completion"]
    both = dict(prompt=data["prompt"], chosen=answers, rejected=answers[::-1])
    out = encoder(both)
    assert out["chosen_ids"] == out["rejected_ids"][::-1]
    for i, v in enumerate(out["chosen_ids"]):
        assert out["prompt_ids"][i] == encoder.codec.prompt(data["prompt"][i][0]["content"])
        assert v[:-1] == encoder.codec.encode(answers[i][0]["content"])
        assert v[-1] == encoder.codec.end
    with pytest.raises(ValueError, match="different completions"):
        encoder(dict(both, rejected=answers))
    with pytest.raises(ValueError, match="Unequal"):
        encoder(dict(both, rejected=answers[1:]))


def test_training_mix_budget(tmp_path):
    from atompile.fetch import atomic_json, digest
    from atompile.mix import VERSION

    encode = tiny()
    encode.sha256 = "local"
    encode.codec.revision = "test"
    raw = pairs()
    tasks = [("powered", "assembly"), ("science", "energy")]
    train = tmp_path / "train.jsonl"
    with train.open("w", encoding="utf-8") as fp:
        for i, (family, task) in enumerate(tasks):
            fp.write(
                json.dumps(dict(family=family, task=task, **{k: v[i] for k, v in raw.items()}))
                + "\n"
            )
    sha = digest(train)
    info = dict(
        version=VERSION,
        sha256=sha,
        bytes=train.stat().st_size,
        selected=2,
        groups={f: {t: {"selected": 1}} for f, t in tasks},
    )
    receipt = tmp_path / "selection.json"
    atomic_json(receipt, info)
    audit = runpy.run_path("scripts/count_sft.py")["measure_mix"]
    result = audit(tmp_path, sha, "gpt-oss", encode)
    assert result["total"]["tokens"] == sum(map(len, encode(raw)["input_ids"]))
    assert result["total"]["supervised_tokens"] == sum(
        token != -100 for labels in encode(raw)["labels"] for token in labels
    )
    assert result["tasks"]["assembly"] == result["config"]["powered"]
    with pytest.raises(ValueError, match="Different mix"):
        audit(tmp_path, "0" * 64, "gpt-oss", encode)
    atomic_json(receipt, dict(info, selected=1))
    with pytest.raises(ValueError, match="counts"):
        audit(tmp_path, sha, "gpt-oss", encode)
