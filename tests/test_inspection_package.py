"""Public model decisions and adapter wiring, with no new measurements required."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from atompile import inspection_release as layout
from atompile import integrity
from scripts.workshop import try_inspection as cli

api, p, c = layout.api, layout.p, layout.c
DRAFT = "1203" * 4
INITIAL = "00100201" * 16


def test_layout(tmp_path):
    source = set(layout.files(Path("reports")))
    source.update(["architecture.json", "questions.json", "statistics.json", "example.json"])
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
    for case in p.CASES:
        for j in c.GROUPS:
            source.add(str(layout.logits(tmp_path, case, j).relative_to(tmp_path)))
    assert integrity.head_files(integrity.INSPECTION_PLAYERS) == source
    assert len(source) == 56
    assert layout.PREDICTIONS == 77824
    assert c.TOTAL == 4096 * (176 + 9 * 176)
    assert all(len(pin) == 64 for pin in layout.implementation().values())
    for name in ("base", "designer", "../tester/fixed", "tester-league-0", "supervised-2731503"):
        with pytest.raises(ValueError):
            layout.weights(tmp_path, name)
    for part in (True, 4, -1):
        with pytest.raises(ValueError):
            layout.logits(tmp_path, "observed", part)


def test_request_format(tmp_path):
    path = tmp_path / "request.json"
    value = dict(draft=DRAFT, initial=INITIAL)
    path.write_text(json.dumps(value))
    assert cli.parse_request(path) == api.question(DRAFT, INITIAL)
    for bad in (
        json.dumps([value]),
        json.dumps({**value, "answers": []}),
        '{"draft":"1111111111111111",' + json.dumps(value)[1:],
        " " * 5000,
    ):
        path.write_text(bad)
        with pytest.raises(ValueError):
            cli.parse_request(path)
    link = tmp_path / "input"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        cli.parse_request(link)


@pytest.mark.parametrize(
    "extra",
    [
        ["--seed", "2731503", "--policy", "base"],
        ["--manifest", "0"],
        ["--live", "--archive", "dataset"],
        ["--request", "q"],
        ["--index", "0", "--request", "q"],
        ["--request", "q", "--case", "shifted", "--live"],
        ["--archive", "data", "--model-sha256", "0"],
    ],
)
def test_cli_disallows_mixed_modes(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["try_inspection", *extra])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def bank():
    return [dict(draft=DRAFT, initial=("1" * 128 if i == 0 else INITIAL)) for i in range(p.EVAL)]


def test_marker_and_wraparound():
    rows = bank()
    ask = layout.request(rows, p.EVAL - 1, "shifted")
    assert ask == api.question(DRAFT, INITIAL, shifted=rows[0]["initial"])
    for i, case in ((-1, "observed"), (True, "shifted"), (0, "train")):
        with pytest.raises(ValueError):
            layout.request(rows, i, case)


def test_live_context():
    pytest.importorskip("torch")
    from nanollm.workshop import inspection_duel as live

    rows = bank()
    req = layout.request(rows, 2047, "shifted")
    group, j, micro = live.context(req, rows, 2047)
    assert len(group) == 16 and j == 15 and micro == 4
    assert group[-1] == req
    with pytest.raises(ValueError):
        live.context(req, rows)
    with pytest.raises(ValueError):
        live.context(req, rows, 2046)
    current = api.question(DRAFT, INITIAL)
    assert live.context(current, None) == ([current], 0, 1)


def test_live_move_reads_native_outputs(monkeypatch):
    torch = pytest.importorskip("torch")
    from nanollm.workshop import inspection_duel as live

    seed = p.SEEDS[0]
    req = api.question(DRAFT, INITIAL)
    priors = api.Priors(
        api.model.Prior(api.model.LOCAL, (0,) * 336),
        api.r.Rates(np.ones(api.SHAPE, np.int64), np.zeros(api.SHAPE, np.int64)),
    )
    run = live.run
    states = run.fit.States(torch.zeros((1, 1)), torch.zeros((1, 16), dtype=torch.long))
    ids = torch.from_numpy(run.previous.columns([DRAFT]))

    class Model:
        active = None

        def __call__(self, *_):
            out = torch.zeros((1, 16, 8), dtype=torch.float32)
            if self.active == "designer":
                out[0, :, -1] = 8
                out[0, 1, 1] = 2
            if self.active == "tester":
                out[0, 0, 0] = 8
                out[0, 15, 7] = 3
            return out

    player = Model()
    monkeypatch.setattr(live.players, "zero", lambda q: setattr(q, "active", None))
    monkeypatch.setattr(run, "restore", lambda path, pin, q: setattr(q, "active", path))
    files = {f"{role}-league-{seed}": (role, role, "pin") for role in c.a.ROLES}
    out, raw = live.single(
        player, files, states, ids, 0, req, "league", seed, lambda force: None, priors
    )
    assert set(raw) == set(api.required("league", seed))
    assert out["designer"]["tooth"] == 1
    assert out["designer"]["cut"] == 1
    assert out["tester"]["checks"] == [127] * 48
    assert raw["base"].shape == (1, 176)


def test_published_model():
    folder = Path("artifacts/experiments/inspection-players")
    if (
        not (folder / "manifest.json").is_file()
        or not (Path("reports") / "inspection-players-replay.json").is_file()
    ):
        pytest.skip("Needs the model export and GPU replay")
    stamp = layout.adapter(folder, Path("reports"))
    example = layout.read(folder / "example.json")
    assert layout.recorded(folder, sha256=stamp["sha256"]) == dict(model=stamp["sha256"], **example)
