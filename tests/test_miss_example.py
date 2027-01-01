"""The portable reader recomputes every first-stop decision with the released helpers."""

import json

import pytest

from atompile import miss_results
from examples.benchmark import first_miss as b


def test_only_questions(monkeypatch, tmp_path, capsys):
    old = b.read

    def check(name):
        assert name == "sign-examples"
        return old(name)

    monkeypatch.setattr(b, "read", check)
    folder = tmp_path / "export"
    b.main(["export", str(folder)])
    caps = capsys.readouterr()
    assert len(json.loads(caps.out)) == 2
    q = [json.loads(x) for x in (folder / "questions.jsonl").read_bytes().splitlines()]
    assert len(q) == 196 and len({x["id"] for x in q}) == 196
    assert all(set(x) == {"prompt", "id"} and "carbon" not in x["prompt"] for x in q)
    assert "0 04+ 39882" in q[0]["prompt"]
    practice = [json.loads(x) for x in (folder / "practice.jsonl").read_bytes().splitlines()]
    assert len(practice) == 88 and sum(sum(v["passes"]) for v in practice) == 491
    b.main(["baseline"])
    raw = capsys.readouterr().out.encode()
    assert b.decode(raw) == b.margin(b.inputs()[1])
    file = tmp_path / "own.jsonl"
    file.write_bytes(raw)
    b.main(["validate", str(file)])
    assert json.loads(capsys.readouterr().out) == dict(accepted=196, sha256=b.files.digest(raw))


def test_no_free_incomplete_schedules():
    _, cases = b.inputs()
    orders = b.margin(cases)
    raw = b.replay(orders)
    rows = raw.splitlines()
    assert b.decode(b"\n".join(reversed(rows))) == orders
    for bad in (
        None,
        [0] * 8,
        list(range(7)),
        list(range(1, 9)),
        [True, 0, *range(2, 8)],
        [0.0, *range(1, 8)],
    ):
        assert not b.valid(bad)
        first = json.dumps({"id": b.ident(0), "order": bad}).encode()
        with pytest.raises(ValueError):
            b.decode(b"\n".join([first, *rows[1:]]))
    for bad in (
        rows[1],
        b"",
        b"[]",
        b"NaN",
        b" ",
        b"0" * 4097,
        b"\xff",
        b'{"id":"miss-000","id":"miss-000","order":[0,1,2,3,4,5,6,7]}',
        b'{"id":"miss-000","order":[0,1,2,3,4,5,6,7],"bonus":1}',
    ):
        with pytest.raises(ValueError):
            b.decode(b"\n".join([bad, *rows[1:]]))
    with pytest.raises(ValueError):
        b.decode(raw + raw)
    with pytest.raises(ValueError):
        b.decode(raw.decode())


def test_every_order_synthetic():
    _, cases = b.inputs()
    methods = b.plans(cases)
    groups = {k: [i for i, r in enumerate(cases) if r["group"] == k] for k in b.GROUPS}
    assert len(methods) == 35
    truth = [
        (
            ["pass"] * 8
            if i % 4 == 0
            else ["invalid", *(["pass"] * 7)]
            if i % 4 == 1
            else [
                ("low", "pass", "return", "pass", "high", "invalid", "pass", "pass")[(i + j) % 8]
                for j in range(8)
            ]
        )
        for i in range(196)
    ]
    official = miss_results.evaluate(methods, truth, groups)
    for k, table in methods.items():
        expected = b.score(b.decode(b.replay(table)), cases, truth)
        for key, panels in expected.items():
            assert official[key]["traces"][k] == b.trace(table, truth, key == "valid_only")
            for group, stats in panels.items():
                assert stats == official[key]["panels"][group]["methods"][k]
    with pytest.raises(ValueError):
        b.trace([list(range(8))], [["missing"] * 8], True)


@pytest.mark.skipif("first-miss" not in b.PINS, reason="Awaiting the full signed scan")
def test_published_orders_and_costs(capsys):
    b.main(["verify"])
    assert json.loads(capsys.readouterr().out)["checked"] == 35
    b.main(["replay", "league"])
    direct = json.loads(capsys.readouterr().out)
    assert direct["study"]["all"]["against_margin"] == b.read("first-miss")["study"]["effect"]
