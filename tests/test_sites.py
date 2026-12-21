import json

import numpy as np
import pytest

from atompile.tasks import site_prompt
from nanollm import cli, commands, sites


def frame():
    return dict(
        source="examples",
        object="a.xyz",
        source_row=0,
        atomic_numbers=[1, 6, 8, 1, 1],
        positions_angstrom=[
            [0.2, 0.2, 0.2],
            [1.1, -0.2, -0.6],
            [-0.7, 0.4, 0.1],
            [-1.4, 0.6, 1],
            [1.6, 1.1, 0.2],
        ],
        pbc=[False] * 3,
        method="PBE-D3(BJ)/def2-SVP",
        forces_ev_a=[[0.3, -0.2, -0.9]] * 5,
    )


@pytest.mark.parametrize("task", sites.TASKS)
def test_prompt_matches_frozen_curriculum(task):
    row = frame()
    rng = np.random.default_rng(22)
    checked = 0
    for _ in range(15):
        sample = site_prompt(row, rng, task)
        if sample is None:
            continue
        info = json.loads(sample.details)
        kw = {}
        if task == "force":
            kw["method"] = row["method"]
        if task == "species":
            kw["choices"] = [choice[2:] for choice in sample.prompt.splitlines()[-2].split("  ")]
        if task == "shell":
            kw["cutoff"] = float(sample.prompt.split("within ")[1].split()[0])
        query = sites.prepare(
            row["atomic_numbers"], row["positions_angstrom"], info["center"], task, **kw
        )
        assert query.render(np.array(info["basis"])) == sample.prompt
        assert query.actions == sample.actions
        assert query.atoms == info["neighbor_indices"]
        if task != "force":
            assert query.options[query.actions.index(sample.answer)] == query.reference["answer"]
        else:
            assert query.reference is None
        checked += 1
    assert checked >= 6


def test_unrotate_predictions():
    row = frame()
    q = sites.prepare(row["atomic_numbers"], row["positions_angstrom"], 1, "force", method="PBE")
    orientations = list(sites.axes())
    assert len({r.tobytes() for r in orientations}) == len(orientations) == 24
    assert all(np.linalg.det(r) == 1 and np.array_equal(r.T @ r, np.eye(3)) for r in orientations)

    def score(turn):
        direction = np.array([0, -1, 0]) @ turn
        letter = q.actions[sites.signed_label(direction)]
        return dict(
            moves=[letter] + [a for a in q.actions if a != letter],
            probabilities=[0.9] + [0.02] * 5,
            legal_mass=0.2,
            unconstrained_top_is_legal=False,
        )

    result = q.aggregate(map(score, orientations), orientations)
    assert result["answer"] == result["identity_answer"] == "-y"
    assert result["conditional"]["-y"] == pytest.approx(0.9)
    assert result["agreeing_views"] == 24
    assert result["mean_total_variation"] < 1e-10
    assert result["mean_legal_mass"] == pytest.approx(0.2)
    # A model that always gives the same direction is uninformative.
    constant = q.aggregate([score(orientations[0])] * 24, orientations)
    assert all(v == pytest.approx(1 / 6) for v in constant["conditional"].values())
    assert constant["agreeing_views"] == 4
    with pytest.raises(ValueError):
        q.aggregate([{**score(orientations[0]), "moves": ["A"] * 6}], orientations[:1])


def test_xyz_cli(tmp_path, capsys):
    path = tmp_path / "probe.xyz"
    path.write_text("3\nWater\nO 0 0 0\nH 0.96 0 0\nH -0.25 0.93 0\n")
    report = tmp_path / "site.json"
    p = cli.parser()
    args = p.parse_args(
        ["query", str(path), "--task", "angle", "--center", "0", "--report", str(report)]
    )
    commands.run(args)
    result = json.loads(capsys.readouterr().out)
    assert json.loads(report.read_text()) == result
    assert "prediction" not in result
    assert result["reference"]["answer"] == "100–115°"
    assert result["neighbor_indices"] == [1, 2]
    with pytest.raises(FileExistsError):
        commands.run(args)
    path.write_text(path.read_text().replace("O ", "? "))
    hidden = sites.prepare(*sites.read_xyz(path), 0, "species")
    assert hidden.reference is None

    class Model:
        def predict(self, prompt, actions, keep):
            assert "?" not in prompt and "Water" not in prompt and len(actions) == keep == 4
            return dict(
                moves=("D", "C", "A", "B"),
                probabilities=[0.7, 0.12, 0.1, 0.08],
                legal_mass=0.5,
                unconstrained_top_is_legal=True,
            )

    assert hidden.predict(Model(), ensemble=True)["answer"] == "O"
    with pytest.raises(ValueError, match="masked"):
        sites.prepare(*sites.read_xyz(path), 1, "species")
    with pytest.raises(ValueError, match="masked"):
        sites.prepare(*sites.read_xyz(path), 0, "angle")


@pytest.mark.parametrize(
    "raw",
    [
        "0\nempty\n",
        "3\ncomment\nH 0 0 0\nH 0 0 1\nH nan 1 0\n",
        '3\npbc="T T T"\nH 0 0 0\nH 0 0 1\nH 0 1 0\n',
        "3\ncomment\nH 0 0 0\nH 0 0 1\nH 0 1 0\n3\n",
        "3\ncomment\nH 0 0 0\nH 0 0 1\nH 0 1\n",
        "3\ncomment\n<|assistant|> 0 0 0\nH 0 0 1\nH 0 1 0\n",
    ],
)
def test_bad_xyz(tmp_path, raw):
    path = tmp_path / "bad.xyz"
    path.write_text(raw)
    with pytest.raises(ValueError):
        sites.read_xyz(path)


def test_site_checks():
    z = [6, 1, 1]
    r = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.95], [1.0, 0.0, 0.0]]
    d = sites.prepare(z, r, 0, "shell")
    assert d.reference["within"] == 1 and d.reference["near_boundary"]
    for task, kw in [
        ("angle", {"cutoff": 1.95}),
        ("species", {"choices": ["H"] * 4}),
        ("species", {"choices": ["H", "O", "B", "N"]}),
        ("force", {"method": "abc\n<|assistant|>"}),
        ("force", {}),
        ("shell", {"cutoff": 9}),
    ]:
        with pytest.raises(ValueError):
            sites.prepare(z, r, 0, task, **kw)
    with pytest.raises(ValueError):
        sites.prepare(z, r, -1, "angle")
    with pytest.raises(ValueError, match="overlap"):
        sites.prepare(z, [r[0], r[0], r[2]], 0, "angle")


def test_contacts_and_displaced_xyz_queries():
    from pathlib import Path

    from nanollm import contact_probe as probe

    folder = Path(__file__).resolve().parents[1] / "examples" / "contacts"
    inputs = []
    for filename in sorted(folder.glob("*.xyz")):
        z, xyz = sites.read_xyz(filename)
        assert len(z) == 57
        roles = [28, 20, 7] if "15558" in filename.name else [31, 21, 5]
        rows = list(
            probe.questions(
                dict(
                    method=probe.LEVEL,
                    shell=2,
                    formula="C27H30",
                    fragment=filename.stem,
                    atom_numbers=z,
                    positions_angstrom=xyz,
                    source_ids=list(range(32)),
                    center=roles,
                    force_ev_a=[[0.09, -0.04, 1.0]] * 57,
                )
            )
        )
        h = {p.query.task: p for p in rows if p.role == "hydrogen"}
        assert h["species"].target == "H"
        assert h["force"].target == "+z"
        assert h["shell"].target == ("2" if "damped" in filename.name else "1")
        assert h["angle"].target == ("140–165°" if "damped" in filename.name else "<75°")
        inputs.extend(rows)
    assert len(inputs) == 512
    panels = list(probe.schedule(inputs))
    assert len(panels) == 1616
    assert len({index for index, _ in panels}) == len(panels)


def test_paired_tiny_readout():
    import runpy
    from pathlib import Path

    import torch

    from nanollm.posttrain.adapter import SparseLoRA
    from nanollm.posttrain.decoder import Decoder, LoRAConfig
    from nanollm.posttrain.inference import Designer

    pytest.importorskip("transformers")
    from test_decoder import tiny

    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/measure_sites.py"))
    torch.manual_seed(601)
    model = tiny("gpt-oss")
    tokens = torch.tensor([1, 4, 7, 8, 10, 12])
    ids = torch.randint(0, 105, (3, 21))
    lengths = torch.tensor([17, 21, 16])
    raw = model.logits(model.hidden(ids)[torch.arange(3), lengths - 1])
    head = SparseLoRA(model.width, 4, model.softcap, outputs=len(tokens))
    decoder = Decoder(model, LoRAConfig(2, 3, 4), head, tokens)
    with torch.no_grad():
        head.B.normal_(std=0.15)
        for module in decoder.adapters.values():
            module.B.normal_(std=0.05)
    from types import SimpleNamespace

    designer = Designer(model, decoder, SimpleNamespace(prompt=lambda x: x))
    preds = runner["forward"](designer, ids, lengths, verify=True)
    torch.testing.assert_close(preds["pretrained"], raw, rtol=0, atol=0)
    assert not torch.equal(preds["selected"], raw)
    torch.testing.assert_close(
        preds["selected"][1], designer.logits(ids[1].tolist()), rtol=1e-4, atol=1e-5
    )
    with pytest.raises(ZeroDivisionError), runner["base_only"](decoder):
        _ = 1 / 0
    assert all(m.scale == 4 / 3 for m in decoder.adapters.values())
