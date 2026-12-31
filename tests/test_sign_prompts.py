import json
from pathlib import Path

import pytest

from atompile import eight_signs as d
from atompile.fetch import digest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import sign_prompts as p  # noqa: E402


def test_rotation_with_full_information():
    q = dict(mass_mDa=121998151, nominal_pN_nm=1070, estimate_udeg=list(range(38120, 38128)))
    text, markers = p.question(q, 6)
    assert "121998151" in text and "1070" in text
    assert "37+ 38126\n37- 38127\n04+ 38120" in text
    assert markers[0] == " Q37+ 38126="
    assert markers[-1] == " Q26- 38125="
    with pytest.raises(ValueError):
        p.question(q, 7)
    with pytest.raises(ValueError):
        p.question(q | dict(name="secret"), 0)
    with pytest.raises(ValueError):
        p.question(q | dict(targets=[1] * 8), 0)


def test_groups():
    for mode, count in [("train", 88), ("test", 196)]:
        rows = list(range(count))
        parts = p.partition(mode)
        assert sum((rows[k] for k in parts), []) == rows
        assert all(len(rows[k]) * 4 % 16 == 0 for k in parts)
    with pytest.raises(ValueError):
        p.partition("new")


def test_every_prompt_unique():
    data = d.build()
    samples = [
        p.question(q["inputs"], s)[0]
        for q in data["training"] + data["evaluation"]
        for s in d.SHIFTS
    ]
    assert len(set(samples)) == len(samples) == 1136


@pytest.mark.skipif(not d.TOKENS.exists(), reason="Await the prompt replay")
def test_prompt_replay():
    receipt = json.loads(d.TOKENS.read_bytes())
    assert receipt["protocol"] == d.PIN
    assert receipt["board"] == digest(d.PLAN)
    descriptors = []
    for mode, n in (("train", 352), ("test", 784)):
        g = receipt["groups"][mode]
        assert sum(v["tokens"]["rows"] for v in g.values()) == n
        for i, row in g.items():
            assert row["source"][p.__name__] == digest(Path(p.__file__))
            assert row["mode"] == mode and row["part"] == int(i)
            assert row["microbatch"] == 4 and row["final_batch"] == 16
            info = row["tokens"]
            assert (info["queries"], info["used"], info["width"]) == (8, 255, 384)
            assert info["tokens"] == 255 * info["rows"] and len(set(info["vocabulary"])) == 14
            descriptors.append(info["inputs"])
    assert len(set(descriptors)) == 3
