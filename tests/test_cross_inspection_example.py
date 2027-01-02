"""Independent, role-specific submissions on the shared 480 gear questions."""

import json

import pytest

from examples.benchmark import cross_inspection as app


@pytest.mark.parametrize("role", app.ROLES)
def test_public_inputs_can_stand_alone(role, tmp_path, monkeypatch):
    old = app.ROOT / app.DRAWINGS
    (tmp_path / app.DRAWINGS).write_bytes(old.read_bytes())
    monkeypatch.setattr(app, "ROOT", tmp_path)
    packet = app.packet(role)
    rows = [json.loads(v) for v in packet.splitlines()]
    assert len(rows) == len({x["drawing"] for x in rows}) == 480
    assert all(set(x) == {"id", "drawing", "prompt"} and x["drawing"] in x["prompt"] for x in rows)
    assert rows[0]["id"] == "cross-" + role + "-0000"
    raw = app.example(role)
    values = app.decode(raw, role)
    assert app.submission(values, role) == raw
    assert app.decode(b"\n".join(reversed(raw.splitlines())), role) == values
    with pytest.raises(ValueError):
        app.truth()
    with pytest.raises(ValueError):
        app.decode(raw, app.ROLES[role == "designer"])
    lines = raw.splitlines()
    with pytest.raises(ValueError):
        app.decode(b"\n".join([lines[1], *lines[1:]]), role)
    with pytest.raises(ValueError):
        app.decode(b"\n".join(lines[:-1]), role)
    for bad in (False, None, "01 " if role == "designer" else "0", 17, 0.0):
        lines[0] = json.dumps(dict(id=app.ident(0, role), answer=bad)).encode()
        with pytest.raises(ValueError):
            app.decode(b"\n".join(lines), role)


def test_cli(tmp_path, capsys):
    data = tmp_path / "blind"
    app.main(["export", str(data)])
    outputs = json.loads(capsys.readouterr().out)
    assert set(outputs) == {"designer.jsonl", "inspector.jsonl"}
    for role in app.ROLES:
        app.main(["example", role])
        raw = capsys.readouterr().out.encode()
        path = tmp_path / (role + "-answers.jsonl")
        path.write_bytes(raw)
        app.main(["validate", role, str(path)])
        info = json.loads(capsys.readouterr().out)
        assert info["questions_sha256"] == outputs[role + ".jsonl"]
        assert info["answers_sha256"] == app.files.digest(raw)
    with pytest.raises(SystemExit):
        app.main(["export", str(data)])


def test_single_opening_across_all_three_designers():
    m = app.game.OPENING
    row = [([0] * 16, 0) for _ in range(16)]
    row[0] = ([m] + [0] * 15, 8)
    row[1] = ([0, m] + [0] * 14, 8)
    table = [row] * 480
    design = {k: [v] * 480 for k, v in zip(app.TEAMS, ("00", "01", "10"), strict=True)}
    inspect = {k: [i] * 480 for i, k in enumerate(app.TEAMS)}
    group = {"designer": design, "inspector": inspect}
    a = app.score(table, group, [0] * 480, "inspector")
    assert a["mean"] == 2 / 3
    assert [a["against"][k]["positive"] for k in app.TEAMS] == [0, 480, 480]
    assert a["against"]["original-league"]["uniform"] == 1 / 16
    assert a["against"]["separate-league"]["optimal_positive"] == 480
    b = app.score(table, group, ["00"] * 480, "designer")
    assert b["starts"] == 8 and b["mean"] == 1 / 16
    assert [b["against"][k]["mean"] for k in app.TEAMS] == [0, 1, 0]
    no_loss = app.play([[row[2]] * 16] * 480, ["00"] * 480, [0] * 480)
    assert no_loss["inspection"]["optimal_positive"] == 0


def test_public_matrix():
    if not app.SCORES:
        pytest.skip("Both policy sets must be published")
    assert app.verify(app.truth()) == {"matches": 27, "questions": 480, "choices": 7680}
