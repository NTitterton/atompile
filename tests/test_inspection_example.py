"""The inspection benchmark accepts only choices a competitor could make from its prompt."""

import base64
import gzip
import json

import pytest

from examples.benchmark import inspect_launches as x

files = x.files


def sample():
    cases = [("0123" * 4, 5, 4), ("3210" * 4, (1 << 127) | 2, 2)]
    key = [[4] * 48, [2] * 48]
    return cases, key


def test_export_without_alternatives(tmp_path, monkeypatch):
    monkeypatch.setattr(x, "ROOT", tmp_path)
    monkeypatch.setattr(x, "PINS", {})

    def write(name, doc):
        data = files.encode(doc)
        (tmp_path / ("inspection-" + name + ".json")).write_bytes(data)
        x.PINS[name] = files.digest(data)

    words = [format(i, "016b") for i in range(x.N)]
    write("drawings", dict(protocol=x.RULE, drafts=words))
    rows = [[w, ["0" * 31 + "5", "0" * 31 + "4", "0" * 64]] for w in words]
    raw = files.encode([rows[j : j + 16] for j in range(0, x.N, 16)])
    archive = gzip.compress(raw, mtime=0)
    (tmp_path / "inspection-initial.json.gz").write_bytes(archive)
    write(
        "initial",
        dict(
            protocol=x.RULE,
            plan=x.PINS["drawings"],
            archive=files.digest(archive),
            payload=files.digest(raw),
            picks=None,
            split="initial",
            drawings=x.N,
            measurements=x.N * x.T,
            repeats=x.N * x.T,
        ),
    )
    for role in x.ROLES:
        folder = tmp_path / role
        x.main(["export", role, str(folder)])
        questions = [json.loads(s) for s in (folder / "questions.jsonl").read_bytes().splitlines()]
        assert len(questions) == 2048
        assert set(questions[0]) == {"id", "prompt"}
        assert all(q["id"] == x.ident(role, i) for i, q in enumerate(questions))
        assert "00  10200000" in questions[0]["prompt"]
        with pytest.raises(SystemExit):
            x.main(["export", role, str(folder)])
    with pytest.raises(SystemExit):
        x.main(["score", "tester", str(tmp_path / "tester/questions.jsonl")])


def test_tester_whole_panel_and_invalid_starts():
    cases, key = sample()
    raw = x.transfer.lines(
        [
            dict(id=x.ident("tester", 0), checks=[False, "2", 128, 1, -1, 2] + [0] * 42),
            dict(id=x.ident("tester", 1), checks=[127] * 48),
        ]
    )
    d = x.score("tester", cases, key, raw)
    assert d["issues"] == {"invalid_starts": 4, "already_failed": 1}
    assert d["invalid"] == 5 and d["caught"] == 90 and d["rate"] == 90 / 96
    also = x.score("tester", cases, key, raw + raw.splitlines()[0] + b"\n")
    assert also["issues"] == {"duplicates": 1}
    assert also["caught"] == 48 and also["invalid"] == 48
    bad = x.transfer.lines(
        [dict(id=x.ident("tester", i), checks=[0] * n) for i, n in enumerate([47, 49])]
    )
    wrong = x.score("tester", cases, key, bad + b"unreadable\n")
    assert wrong["invalid"] == 96 and wrong["rate"] == 0.0
    assert wrong["issues"] == {"invalid_rows": 2, "unreadable_lines": 1}
    with pytest.raises(ValueError):
        x.decoded(b"\n" * 4097, cases)
    with pytest.raises(ValueError):
        x.trits(5, 2)


def test_replay_and_real_loss_units():
    cases, key = sample()
    key[1][28] = cases[1][1] | 1
    actions = {
        "designer": {"example": base64.b64encode(bytes([0, 28])).decode()},
        "tester": {"example": base64.b64encode(bytes([0] * 48 + [127] * 48)).decode()},
    }
    moves = x.replay("designer", actions, "example", n=2)
    probes = x.replay("tester", actions, "example", n=2)
    score = x.score("designer", cases, key, moves)
    assert score["strict"] == 1 and score["damaged"] == 1 and score["net"] == 0
    assert score["restored"] == score["lost"] == 1
    assert x.score("tester", cases, key, probes)["caught"] == 95
    assert x.score("tester", cases, key, moves)["invalid"] == 96
    assert x.score("designer", cases, key, probes)["invalid"] == 2
    with pytest.raises(ValueError):
        x.replay("tester", actions, "example", n=1)
    with pytest.raises(ValueError):
        x.score("tester", cases, key[:-1], probes)


def test_input_receipts_when_ready():
    if "initial" not in x.PINS:
        pytest.skip("Await the registered observations")
    cases = x.inputs()
    assert len(cases) == 2048 and len(x.questions("tester", cases)) == 2048
    assert cases[0][0] == "2223302001332302"


def test_saved_cases_when_available():
    if "result" not in x.PINS:
        pytest.skip("Collect predictions before revealing launch results")
    cases = x.inputs()
    summary = x.verify(cases, x.answers(cases))
    assert summary["checked"] == 66
    assert summary["possible_repairs"] >= max(summary["counts"]["observed"]["designer"].values())
    assert summary["possible_inspections"] >= max(summary["counts"]["observed"]["tester"].values())
