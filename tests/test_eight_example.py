"""Exercise the model-free API with submitted answers in arbitrary row order."""

import json
import random

import pytest

from examples.benchmark import eight_moves as game


def test_published_examples(capsys):
    game.main(["show", "0"])
    first = json.loads(capsys.readouterr().out)
    assert first["drawing"] == "X11031320102002Y"
    assert "3110313201020020" not in first["prompt"]
    game.main(["show", "0", "00"])
    a = json.loads(capsys.readouterr().out)
    assert a["drawing"] == "0X103132010200Y0"
    game.main(["show", "0", "00", "--simultaneous"])
    b = json.loads(capsys.readouterr().out)
    assert b["drawing"] == "3X103132010200Y0" and b["id"] != a["id"]
    game.main(["show", "0", *(["12"] * 8)])
    assert json.loads(capsys.readouterr().out)["final"] == "1111111122222222"


@pytest.mark.parametrize(
    "code", [2, None, False, "31 ", "4", "01\n", "10.0", "XY", "０２", "0", "04"]
)
def test_invalid_digits(code):
    with pytest.raises(ValueError):
        game.answer(code)


def test_drawings_alone_allow_a_full_run(tmp_path, monkeypatch, capsys):
    f = tmp_path / "eight-drawings.json"
    f.write_bytes((game.ROOT / f.name).read_bytes())
    monkeypatch.setattr(game, "ROOT", tmp_path)
    paths = []
    for j in range(8):
        game.main(["round", *paths, "--constant", "00"])
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 120
        p = tmp_path / f"answers-{j}"
        p.write_text("\n".join(reversed(lines)) + "\n")
        paths.append(str(p))
    game.main(["round", *paths])
    all_wheels = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert len(all_wheels) == 120
    assert all(
        r == dict(index=i, actions=["00"] * 8, final="0" * 16) for i, r in enumerate(all_wheels)
    )
    with pytest.raises(ValueError):
        game.advance(game.drawings(), [tmp_path / "answers-0"] * 2)
    f.write_text("{}")
    with pytest.raises(ValueError):
        game.drawings()


def test_changed_order_duplicate_and_stale_ids():
    rows = game.drawings()
    questions = [game.query(r, []) for r in rows]
    lines = [json.dumps(dict(id=q["id"], answer="13")) for q in questions]

    def raw(z):
        return "\n".join(z).encode()

    assert game.responses(raw(lines), questions) == ["13"] * len(rows)
    for case in (
        lines[:-1],
        lines[:119] + lines[:1],
        lines[1:] + ["{}"],
        lines + [lines[0]],
        lines[:119] + [lines[-1].replace('"13"', "13")],
        lines[:119] + ['{"id":"test","id":"test","answer":"33"}'],
    ):
        with pytest.raises(ValueError):
            game.responses(raw(case), questions)
    other = [game.query(r, ["00"]) for r in rows]
    with pytest.raises(ValueError):
        game.responses(raw(lines), other)


def test_final_drawing_has_exactly_the_sixteen_submitted_digits():
    rng = random.Random(313)
    for r in game.drawings():
        codes = [str(rng.randrange(4)) + str(rng.randrange(4)) for _ in range(8)]
        w = game.frame(r, codes)
        for j, (x, y) in enumerate(r["sites"]):
            assert w[x] + w[y] == codes[j]
            assert game.query(r, codes[:j])["drawing"] in game.query(r, codes[:j])["prompt"]
        with pytest.raises(ValueError):
            game.query(r, codes)
        with pytest.raises(ValueError):
            game.frame(r, codes + ["11"])
