"""Every query sees the complete starting pattern and no replacements."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import one_inspection as p
from atompile.fetch import digest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import inspection_prompts as pack  # noqa: E402


def test_unique_rows_and_all_starts():
    row = np.zeros(128, dtype=np.uint8)
    row[7:9] = [1, 2]
    row[126] = 1
    word = "0123" * 4
    prompt, items = pack.question(word, row)
    assert word in prompt and "".join(map(str, row)) in prompt
    assert len(items) == 16
    assert items[0] == " Q00 0 00000001="
    assert items[1] == " Q01 1 20000000="
    assert items[-1] == " Q15 3 00000010="
    with pytest.raises(ValueError):
        pack.question(word, row[:-1])
    with pytest.raises(ValueError):
        pack.question(word, np.zeros_like(row))


def test_roll_before_partition():
    words = ["".join(str((i >> s) & 3) for s in range(0, 32, 2)) for i in range(p.EVAL)]
    obs = np.random.default_rng(14).integers(0, 3, (p.EVAL, 128), dtype=np.uint8)
    rolled = pack.condition(words, obs, "shifted")
    assert np.array_equal(rolled[-1], obs[0])
    assert np.array_equal(rolled[:-1], obs[1:])
    assert np.array_equal(pack.condition(words, obs, "observed"), obs)
    with pytest.raises(ValueError):
        pack.condition(words[:512], obs[:512], "shifted")


def test_prompt_receipt_if_available():
    if not p.TOKENS.exists():
        pytest.skip("Await the training tokenizer check")
    data = json.loads(p.TOKENS.read_bytes())
    assert data["training"] == digest(p.DEV)
    assert data["protocol"] == p.PIN
    groups = data["groups"]
    assert len(groups) == 5
    inputs = set()
    for ix, entry in groups.items():
        assert int(ix) == entry["part"]
        assert entry["source"][pack.__name__] == digest(Path(pack.__file__))
        assert entry["mode"] == "train"
        assert entry["microbatch"] == 4
        tokens = entry["tokens"]
        assert tokens["rows"] == 512 and tokens["width"] == 384 and tokens["used"] == 377
        assert tokens["tokens"] == 377 * 512
        assert tokens["queries"] == 16 and len(set(tokens["vocabulary"])) == 14
        inputs.add(tokens["inputs"])
    assert len(inputs) == 5
