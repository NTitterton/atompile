"""Test complete submissions, edit order, payments and the two-priority ablation."""

import json

import pytest

from examples.benchmark import first_check as f


@pytest.fixture(scope="module")
def data():
    return f.game.load()


def test_policy(data):
    initial = f.game.Sweep(data, 421).start()
    working = set(initial["working"])
    reserve = set(initial["reserve"])
    for reverse in (False, True):
        ordinary = (
            sorted(working - reserve, reverse=reverse)
            + sorted(reserve, reverse=reverse)
            + sorted(set(range(128)) - working, reverse=reverse)
        )
        starts = sorted(working)[:48]
        attempts = f.priorities(initial, 30, starts, reverse)
        order = []
        for m, seq in attempts:
            order.append(m)
            assert list(seq) == [starts[m]] + [j for j in ordinary if j != starts[m]]
        assert order == [30] + [i for i in sorted(range(48), reverse=reverse) if i != 30]
    for check in ([True] * 48, [125] * 48, [0], [None] * 48):
        with pytest.raises(ValueError):
            list(f.priorities(initial, 0, check))


def test_default_and_reversed_traversals(data):
    info, rows = f.contest(data)
    assert info["verified"] == 88 and info["calls"] == 260998 and len(rows) == 2048
    assert rows[421] == (128, 4, -1, -1)
    assert f.contest(data, backwards=True) == (info, rows)


def test_match(data):
    n = 421
    starts = f.game.Sweep(data, n).start()["working"]
    for reverse in (False, True):
        for flag in (False, True):
            g = f.run(data, n, {n: 30}, {n: [starts[-1]] * 48} if flag else None, reverse=reverse)
            assert g.done == "verified" and g.proof == (30, 125 if reverse else 14)
            assert g.calls[0][0] == 30
            if flag:
                assert g.calls[0][1] == starts[-1]
            assert len(g.used) == 1
            assert f.game.validate(data, f.game.canonical(g.record()).encode()).proof == g.proof


def answers(data, role):
    for i in range(2048):
        o = dict(id=f"inspect.{role}.{i:04d}")
        if role == "designer":
            o["move"] = i % 48
        else:
            o["checks"] = f.game.Sweep(data, i).start()["working"][:48]
        yield json.dumps(o).encode()


@pytest.mark.parametrize("role,field", [("designer", "move"), ("tester", "checks")])
def test_legal(data, role, field):
    lines = list(answers(data, role))
    assert f.proposals(data, b"\n".join(lines), field) == f.proposals(
        data, b"\r\n".join(lines[::-1]) + b"\r\n", field
    )
    bad = [
        b"null",
        b"{}",
        b"\xff",
        lines[10],
        b" " * 4097,
        lines[421].replace(b"{", b'{"id":"a",', 1),
    ]
    row = json.loads(lines[421])
    for v in (
        [True, None, [], 0.0, 48, -1]
        if field == "move"
        else [[True] * 48, [125] * 48, [1] * 49, [None] * 48, {}]
    ):
        bad.append(json.dumps(row | {field: v}).encode())
    for change in bad:
        with pytest.raises(ValueError):
            f.proposals(data, b"\n".join(lines[:421] + [change] + lines[422:]), field)
    for alter in (lines[1:], lines + lines[:1]):
        with pytest.raises(ValueError):
            f.proposals(data, b"\n".join(alter), field)


def test_cli(data, tmp_path, capsys):
    a = tmp_path / "designer"
    b = tmp_path / "tester"
    out = tmp_path / "saved"
    a.write_bytes(b"\n".join(answers(data, "designer")))
    b.write_bytes(b"\n".join(answers(data, "tester")))
    flags = [
        "--moves",
        str(a),
        "--checks",
        str(b),
        "--draft",
        "421",
        "--save",
        str(out),
        "--reverse",
    ]
    f.main(flags)
    r = json.loads(capsys.readouterr().out)
    m = f.game.validate(data, out.read_bytes())
    assert m.calls[0][0] == 421 % 48 and r["calls"] == len(m.calls) and r["reverse"]
    with pytest.raises(SystemExit):
        f.main(flags)
    with pytest.raises(SystemExit):
        f.main(["--save", str(out)])
