"""The public Support Players layout includes readouts but no new test outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from atompile import integrity
from atompile import support_release as layout
from scripts.workshop import try_supports as cli

p, c, api = layout.p, layout.c, layout.api
X = dict(removed=[3, 8, 10, 11, 19], menu=[50, 39, 36, 38])


def test_layout(tmp_path):
    source = set(layout.files(Path("reports")))
    source.update(["architecture.json", "example.json"])
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = layout.weights(tmp_path, name)
        assert path.relative_to(tmp_path).parts == (
            role,
            phase,
            str(seed),
            "adapter_model.safetensors",
        )
        source.add(str(path.relative_to(tmp_path)))
        source.add(str(path.with_name("adapter_config.json").relative_to(tmp_path)))
    for j in layout.GROUPS:
        source.add(str(layout.logits(tmp_path, "test", j).relative_to(tmp_path)))
    assert integrity.head_files(integrity.SUPPORT_PLAYERS) == source
    assert len(source) == 48
    assert layout.PREDICTIONS == 12160
    assert layout.PREDICTIONS * layout.m.WIDTH == 243200
    assert all(len(pin) == 64 for pin in layout.implementation().values())
    for name in ("base", "designer", "../tester/fixed", "tester-league-0", "supervised-2731503"):
        with pytest.raises(ValueError):
            layout.weights(tmp_path, name)
    for part in (True, 2, -1):
        with pytest.raises(ValueError):
            layout.logits(tmp_path, "test", part)


def test_question_format(tmp_path):
    file = tmp_path / "wheel.json"
    file.write_text(json.dumps(X))
    assert cli.parse_request(file) == X
    link = tmp_path / "link"
    link.symlink_to(file)
    with pytest.raises(ValueError):
        cli.parse_request(link)
    for value in (
        "[1,2]",
        "{}",
        json.dumps(X).replace("{", '{"removed":123456789,', 1),
        json.dumps(dict(X, actual_pN_nm=1000)),
        " " * 4097,
    ):
        file.write_text(value)
        with pytest.raises(ValueError):
            cli.parse_request(file)


@pytest.mark.parametrize(
    "args",
    [
        ["--live", "--archive", "data"],
        ["--index", "0", "--request", "wheel.json"],
        ["--request", "wheel.json"],
        ["--policy", "base", "--seed", str(p.SEEDS[0])],
        ["--archive", "data", "--model-sha256", "bad"],
        ["--manifest", "bad"],
    ],
)
def test_cli(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["try_supports.py", *args])
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2


def test_board(tmp_path):
    board = layout.read(p.QUESTIONS)
    path = tmp_path / p.QUESTIONS.name
    path.write_bytes(p.encode(board))
    rows = layout.questions(tmp_path)
    assert layout.request(rows, 159) == {k: rows[-1][k] for k in api.FIELDS}
    board["panels"]["test"][0]["margins"] = [0] * 4
    path.write_bytes(p.encode(board))
    with pytest.raises(ValueError, match="example"):
        layout.questions(tmp_path)


def test_blocks(tmp_path):
    pytest.importorskip("safetensors")
    from safetensors.numpy import save_file

    rows = layout.read(p.QUESTIONS)["panels"]["test"]
    for j, n in enumerate(api.CONTEXTS):
        file = layout.logits(tmp_path, "test", j)
        file.parent.mkdir(exist_ok=True)
        data = {k: np.zeros((n, 20), np.float32) for k in c.order(False)}
        data["base"][:, 4 + j :: 4] = 2
        save_file(data, file)
        item = layout.single(tmp_path, rows, (95, 96)[j], "base", None)
        assert item["diameter"] == [j] * 4
        assert item["restoration"] == min(item["request"]["menu"])


@pytest.mark.parametrize("n,pos", [(4, 0), (16, 12)])
def test_live_pair(monkeypatch, n, pos):
    torch = pytest.importorskip("torch")
    from nanollm.workshop import support_duel as live

    states = live.run.fit.States(torch.zeros((n, 1)), torch.zeros((n, 5), dtype=torch.long))
    seed = p.SEEDS[0]
    row = api.expand(layout.read(p.QUESTIONS)["features"], X)

    class Model:
        active = None

        def __call__(self, *args):
            out = torch.zeros((n, 20), dtype=torch.float32)
            out[:pos, 1::2] = 8
            if self.active == "design":
                for i in p.SHIFTS:
                    out[pos + i, (2 - i) % 4] = 10
            if self.active == "challenge":
                out[pos:, 7::4] = 2
            return out

    files = {f"{role}-league-{seed}": (role, role, "pin") for role in c.ROLES}
    monkeypatch.setattr(live.players.shared, "zero", lambda model: setattr(model, "active", None))
    monkeypatch.setattr(
        live.run.prior, "restore", lambda path, pin, model: setattr(model, "active", path)
    )
    out, _ = live.single(Model(), files, states, pos, row, "league", seed, lambda force: None)
    assert out["request"] == X and out["restoration"] == 36
    assert out["selected_axis"] == 3 and out["diameter"] == [3] * 4
    with pytest.raises(ValueError, match="aligned"):
        live.single(Model(), files, states, pos + 1, row, "league", seed, lambda force: None)


def test_published_model():
    folder = Path("artifacts/experiments/support-players")
    if (
        not (folder / "manifest.json").is_file()
        or not (Path("reports") / "support-players-replay.json").is_file()
    ):
        pytest.skip("Needs the model export and GPU replay")
    stamp = layout.adapter(folder, Path("reports"))
    example = layout.read(folder / "example.json")
    assert layout.recorded(folder, sha256=stamp["sha256"]) == dict(model=stamp["sha256"], **example)
