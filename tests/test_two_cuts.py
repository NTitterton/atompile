"""Exercise the blind export and verify an independent standard-library replay."""

import base64
import gzip
import json
import struct

import pytest

from examples.benchmark import two_cuts as c


def fake():
    out = {}
    for split, n in c.SIZES.items():
        rows = []
        for v in range(n // 120):
            for x, y in c.PAIRS:
                z = list(c.CODES[v] + "0" * 12)
                z.insert(x, "X")
                z.insert(y, "Y")
                rows.append("".join(z))
        out[split] = rows
    return dict(version="brake-drawings-1", protocol=c.PIN, drafts=out)


def test_questions_read_only_the_drawing_receipt(tmp_path, monkeypatch, capsys):
    def access(name):
        assert name == "brake-drawings.json"
        return fake()

    monkeypatch.setattr(c, "read", access)
    q = tmp_path / "q"
    c.main(["export", str(q)])
    ids = json.loads(capsys.readouterr().out)
    assert len(ids) == 4
    for split in c.SPLITS:
        for role in ("designer", "inspector"):
            name = f"{split}-{role}.jsonl"
            raw = (q / name).read_bytes()
            assert ids[name] == c.files.digest(raw)
            items = [json.loads(v) for v in raw.splitlines()]
            assert len(items) == c.SIZES[split]
            assert items[0]["id"] == f"cuts-{split}-0000"
            assert all(
                set(v) == {"id", "drawing", "prompt"} and v["drawing"] in v["prompt"] for v in items
            )
            assert ("switching" in items[0]["prompt"]) == (role == "inspector")
            flag = ["--inspector"] if role == "inspector" else []
            c.main(["example", split, *flag])
            answers = capsys.readouterr().out.encode()
            f = tmp_path / name
            f.write_bytes(answers)
            c.main(["validate", split, str(f), *flag])
            verified = json.loads(capsys.readouterr().out)
            assert verified == dict(answers=len(items), split=split, sha256=c.files.digest(answers))
            assert set(c.decode(answers, split, bool(flag))) == ({0} if flag else {"00"})
    with pytest.raises(SystemExit):
        c.main(["export", str(q)])


@pytest.mark.parametrize("inspector", [False, True])
def test_reordered_submissions_and_wrong_types(inspector):
    answers = ([*range(16)] if inspector else list(c.CODES)) * 30
    raw = c.submission("test", answers, inspector)
    lines = raw.splitlines()
    assert c.decode(b"\n".join(reversed(lines)), "test", inspector) == answers
    for bad in (
        raw[: -len(lines[-1]) - 1],
        raw + lines[0],
        b"\n" + raw,
        raw.replace(lines[-1], lines[0]),
        raw.replace(b"test-0000", b"repeat-0000"),
        b" " * 4096 + raw,
        raw.replace(b'{"answer":', b'{"answer":null,"answer":', 1),
        raw.replace(b'{"answer":', b'{"extra":1,"answer":', 1),
    ):
        with pytest.raises(ValueError):
            c.decode(bad, "test", inspector)
    for bad in (
        [16, -1, False, True, 0.5, "0", None]
        if inspector
        else [0, 1, True, "1", "14", " 11", "01\n", None]
    ):
        with pytest.raises(ValueError):
            c.submission("test", [bad, *answers[1:]], inspector)
    with pytest.raises(ValueError):
        c.decode(raw, "repeat", inspector)
    with pytest.raises(ValueError):
        c.decode(raw, "test", not inspector)


def test_filling_and_launch_intersection():
    assert c.fill("21X1011122020Y31", "21") == "2121011122020131"
    for invalid in ("X000", "0000000000000000", "YX00000000000000", "XY00040000000000"):
        with pytest.raises(ValueError):
            c.holes(invalid)
    mask = 1 | (1 << 7) | (1 << 8) | (1 << 127)
    masks = [f"{mask:032x}"] * 4 + [f"{mask - 1:032x}"]
    raw = struct.pack("<9I", 2_000_000, 1, 1, 3, 2, 2, 1000, 1001, 1001)
    row = [masks, base64.b64encode(raw).decode(), "0" * 64]
    assert c.outcome(row) == ([1, 666667] + [0] * 13 + [1_000_000], 3)
    assert c.outcome([["0" * 32] * 5, "", "0" * 64]) == ([0] * 16, 0)
    for bad in (
        [masks, "", row[2]],
        [masks[:-1], *row[1:]],
        [masks, row[1], "0" * 63],
        [masks, "!" * 48, row[2]],
        [masks, base64.b64encode(bytes(36)).decode(), row[2]],
    ):
        with pytest.raises(ValueError):
            c.outcome(bad)


def test_score_ties_robust_starts_and_inspection():
    f = c.OPENING
    one = ([f] + [0] * 15, 8)
    two = ([0, f] + [0] * 14, 8)
    zero = ([0] * 16, 0)
    both = ([f, f] + [0] * 14, 16)
    table = [[one, two] + [zero] * 14, [one, both] + [zero] * 14]
    assert c.score(table, ["00", "00"], [1, 0]) == dict(
        credit=2 * f,
        mean=1 / 16,
        robust=16,
        starts=8,
        shortfall=1 / 32,
        rank=1.5,
        best=1,
        sole_best=0,
        tied_best=1,
        inspection=dict(total=f, regret=0.5, score=0.5, worst=1.0, optimal=1, positive=1),
    )
    assert c.score(table, ["01", "01"])["sole_best"] == 1
    with pytest.raises(ValueError):
        c.score(table, ["00"])
    with pytest.raises(ValueError):
        c.score(table, ["00", "00"], [0, 16])


def test_gzip_pins_and_output_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "ROOT", tmp_path)
    data = gzip.compress(b'{"x":1}' + b" " * 2048, mtime=0)
    f = tmp_path / "packed.gz"
    f.write_bytes(data)
    monkeypatch.setattr(c, "PINS", {f.name: c.files.digest(data)})
    assert c.read(f.name) == {"x": 1}
    monkeypatch.setattr(c, "MAX", 80)
    with pytest.raises(ValueError, match="decompressed"):
        c.read(f.name)
    f.write_bytes(gzip.compress(b"[]", mtime=0))
    with pytest.raises(ValueError, match="Changed"):
        c.read(f.name)
    with pytest.raises(ValueError, match="awaiting"):
        c.read("bad-name")


def test_independent_replay_of_an_artificial_panel():
    import numpy as np

    from atompile import brake_results as original

    rng = np.random.default_rng(71)
    n = 11
    x = rng.integers(0, 8_000_001, (n, 16, 16), dtype=np.int64)
    x[1] = x[1, 2]
    cnt = np.full((n, 16), 128, dtype=np.int64)
    designers = [
        "supervised",
        "fixed",
        "league",
        "base",
        "constant",
        "position",
        "zero",
        "local",
        *map(str, range(9)),
    ]
    votes = {name: [c.CODES[j] for j in rng.integers(0, 16, n)] for name in designers}
    challenges = {k: rng.integers(0, 16, n).tolist() for k in designers[:3] + designers[-9:]}
    q = original.report(list(range(n)), x, cnt, votes, challenges)
    table = [[(v, 128) for v in row] for row in x.tolist()]
    play = dict(votes=dict(test=votes), challenges=dict(test=challenges))
    report = dict(panels=dict(test=q))
    assert c.verify("test", table, play, report) == dict(drawings=n, designers=17, matches=36)
    q["inspectors"]["league"]["policies"]["0"]["total"] += 1
    with pytest.raises(ValueError, match="inspector"):
        c.verify("test", table, play, report)


def test_question_release(tmp_path, capsys):
    real = c.drawings()
    assert {key: len(rows) for key, rows in real.items()} == c.SIZES
    assert all(s.count("0") == 14 for s in real["repeat"])
    assert len({c.fill(d, k) for d in real["repeat"] for k in c.CODES}) == 1129
    prompts = tmp_path / "q"
    c.main(["export", str(prompts)])
    digests = json.loads(capsys.readouterr().out)
    for split in c.SPLITS:
        for role in ("designer", "inspector"):
            name = f"{split}-{role}.jsonl"
            data = (prompts / name).read_bytes()
            assert digests[name] == c.files.digest(data)
            assert [json.loads(line)["drawing"] for line in data.splitlines()] == real[split]


def test_locked_practice_and_checked_outcomes(capsys):
    panels = c.drawings()
    if "brake-tasks.json" not in c.PINS:
        with pytest.raises(ValueError, match="awaiting"):
            c.practice(panels)
        return
    rows = c.practice(panels)["practice.jsonl"].splitlines()
    assert len(rows) == 1920
    from atompile import brake_tasks

    table = brake_tasks.unpack(c.read("brake-tasks.json")["matrix"])
    for i, raw in enumerate(rows):
        q = json.loads(raw)
        assert q == dict(
            id=c.ident("train", i),
            drawing=panels["train"][i],
            divisor=8_000_000,
            payoffs=dict(zip(c.CODES, table[i].tolist(), strict=True)),
        )
    if "brake-results.json" not in c.PINS:
        with pytest.raises(ValueError, match="awaiting"):
            c.truth("test", panels["test"])
        return
    c.main(["verify"])
    assert json.loads(capsys.readouterr().out) == {
        k: dict(designers=17, drawings=c.SIZES[k], matches=36) for k in c.SPLITS
    }
    c.main(["replay", "repeat", "league", "--against", "league"])
    observed = json.loads(capsys.readouterr().out)
    published = c.read("brake-results.json")["panels"]["repeat"]
    assert observed["mean"] == published["actors"]["league"]["mean"]
    assert (
        observed["inspection"]["total"]
        == published["inspectors"]["league"]["policies"]["league"]["total"]
    )
