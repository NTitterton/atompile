"""Compare independent table calculations to the paired policy analysis."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from atompile import cli
from atompile import shim_results as reader
from nanollm.workshop import drive_replay, shims
from nanollm.workshop import shim_archive as archive


class Tables:
    def __init__(self):
        self.games = []
        self.decisions = []

    def batches(self, table, split):
        assert split == "test"
        values, schema = {
            "games": (self.games, archive.GAMES),
            "decisions": (self.decisions, archive.DECISIONS),
        }[table]
        yield from pa.Table.from_pylist(values, schema=schema).to_batches(max_chunksize=107)


def artificial(rng, n):
    z = {"base": torch.from_numpy(rng.standard_normal((n, 14)).astype("float32"))}
    for seed in reader.SEEDS:
        for role in reader.ROLES:
            key = archive.fit.name(seed, role)
            width = 8 if role == "tester" else 6
            z[key] = torch.from_numpy(rng.standard_normal((n, width)).astype("float32"))
    raw, actions = archive.audit.decisions(z, n)
    return dict(choices=actions, logits=raw)


@pytest.fixture(scope="module")
def fake():
    """The scheduled inputs with independent synthetic outcomes."""
    rng = np.random.default_rng(1440)
    n = reader.SIZES["test"]
    doc = dict(
        scores=artificial(rng, n),
        alternate=artificial(rng, n),
        controls={k: rng.integers(0, 6, n).tolist() for k in reader.CONTROLS},
    )
    data = Tables()
    expected = {}
    for panel in reader.SIZES:
        labels = []
        for i, site in enumerate(shims.sites()[panel]):
            by_build = {
                b: dict(passed=rng.integers(0, 2, 8).tolist(), work=0.0)
                for b in shims.choices(site)
            }
            case = [by_build[b] for b in shims.choices(site)]
            labels.append(case)
            row = archive.game_row(panel, i, site, case)
            data.games.append(row)
            data.decisions.extend(archive.decisions(row, i, doc))
        expected[panel] = labels
    return data, doc, expected


def check(actual, reference):
    for k, v in actual["results"].items():
        assert all(value == reference["results"][k][key] for key, value in v.items())
    for k, v in actual["paired"].items():
        assert v == reference["paired"][k]["score"]
    assert actual["uniform"] == reference["references"]["uniform"]


def test_equivalent_analysis_and_requests(fake):
    data, doc, labels = fake
    assert len(data.decisions) == 5712
    groups = reader.read(data)
    for k, items in groups.items():
        check(reader.summarize(items), archive.match.analyze(doc, k, labels[k]))
        for seed in reader.SEEDS:
            for role in reader.DESIGNERS:
                r = reader.example(items[0], role, seed)
                machine, site = drive_replay.request(r["request"])
                assert site == shims.sites()[k][0]
                assert machine == shims.choices(site)[shims.CODES.index(r["mounting"])]
                assert r["tester"] == doc["scores"]["choices"][archive.fit.name(seed, "tester")][0]


@pytest.mark.parametrize(
    "damage",
    ["miss", "repeat", "score", "logits", "symbol", "id", "candidate", "extra", "decision"],
)
def test_refuse_misaligned_deployments(fake, damage):
    data, _, _ = fake
    d = deepcopy(data)
    if damage == "miss":
        d.decisions.pop()
    if damage == "repeat":
        d.decisions[-17]["alternate"] = (d.decisions[-17]["alternate"] + 1) % 6
    if damage == "score":
        d.games[0]["score"][0] += 1
    if damage == "logits":
        d.decisions[1]["logits"][0] = float("nan")
    if damage == "symbol":
        d.decisions[2]["symbol"] = "invalid"
    if damage == "id":
        d.games[0]["id"] = "train.0000"
    if damage == "candidate":
        d.games[1]["candidate"][0] = 1
    if damage == "extra":
        d.decisions.append({**d.decisions[0], "id": "unknown"})
    if damage == "decision":
        d.decisions.append(d.decisions[0])
    with pytest.raises(ValueError):
        reader.read(d)


def test_cli(fake, tmp_path, monkeypatch, capsys):
    data, _, _ = fake
    folder = tmp_path / "shims"
    folder.mkdir()
    (folder / "manifest.json").touch()
    data.sha256 = "a" * 64
    monkeypatch.setattr(
        reader.guide, "read", lambda: dict(editions=dict(shims=dict(manifest=data.sha256)))
    )
    monkeypatch.setattr(reader, "Snapshot", lambda path, sha256: data)
    path = tmp_path / "request.json"

    def run(*args):
        cli.run(cli.parser().parse_args(["shims", "--root", str(tmp_path), *args]))

    run("--panel", "refine", "--json")
    assert json.loads(capsys.readouterr().out)["installations"] == 32
    run("--repeats", "--json")
    assert json.loads(capsys.readouterr().out)["matched_sites"] == 32
    run("--repeats")
    assert "neighbors-supervised" in capsys.readouterr().out
    run("--site", "0", "--request", str(path), "--json")
    assert json.loads(capsys.readouterr().out)["request"] == json.loads(path.read_bytes())
    with pytest.raises(FileExistsError):
        run("--site", "0", "--request", str(path))
    for args in (
        ["--seed", "2731503"],
        ["--site", "32", "--panel", "refine"],
        ["--resolution", "--panel", "refine"],
        ["--repeats", "--panel", "endurance"],
        ["--repeats", "--policy", "fixed"],
    ):
        with pytest.raises(ValueError):
            run(*args)


def test_published_games():
    note = reader.guide.read()["editions"].get("shims")
    root = Path("artifacts/tables/shims")
    if not note or any(
        not (root / "data" / t / k).is_dir() for t, k in reader.TEST + reader.RESOLUTION
    ):
        pytest.skip("Requires the four public Shims tables")
    db = reader.Snapshot(root, sha256=note["manifest"])
    expected = json.loads(Path("reports/shims.json").read_bytes())
    for panel, items in reader.read(db).items():
        check(reader.summarize(items), expected["panels"][panel])
    checked = reader.repeats(reader.read(db))
    assert checked["limits"]["test"] == dict(
        complete_possible=58,
        incompatible=89,
        impossible=109,
        unavoidable=[0, 0, 0, 4, 45, 44, 44, 95],
    )
    assert checked["survivors"]["league"] == [[8], [8], [8, 25]]
    assert checked["survivors"]["supervised"] == [[], [], []]
    assert checked["survivors"]["neighbors"] == [[21, 25]] * 3
    assert checked["survivors"]["fixed"] == [[8, 21, 25]] * 3
    for panel, comp in checked["comparisons"].items():
        for pair in ("league-supervised", "league-neighbors"):
            assert comp[pair]["gap"] == pytest.approx(
                expected["panels"][panel]["paired"][pair]["score"]
            )
    results = reader.resolution(db)
    reference = json.loads(Path("reports/shim-resolution.json").read_bytes())
    for kind in ("speed", "torque"):
        assert all(v == reference[kind][k] for k, v in results[kind].items())
    assert results["regret"] == reference["rankings"]["regret"]


def test_resolution_tables(monkeypatch):
    from types import SimpleNamespace

    # Force a zero correction at half the sites. Count the physical builds
    # and the available actions separately, including after a verdict flips.
    initial = []
    fine = []
    for i in range(132):
        inputs = shims.game.Installation(0, 0 if i % 2 else 1, 0, 0, 0, 0)
        before = [dict(passed=[1] * 8, work=1.0) for _ in range(6)]
        after = deepcopy(before)
        for j in [0, 3]:
            after[j]["passed"][7] = 0
        initial.append(archive.game_row("train", i, inputs, before))
        if i >= 4:
            fine.append(archive.game_row("resolution", i, inputs, after))
    monkeypatch.setattr(reader.game, "training", lambda root, sha256: iter(initial))

    def get(db, key, split):
        assert (key, split) == ("games", "resolution")
        return iter(fine)

    monkeypatch.setattr(reader, "rows", get)
    db = SimpleNamespace(root=None, sha256="a" * 64)
    info = reader.resolution(db)
    assert info["torque"]["changes"] == 256
    assert info["torque"]["physical_changes"] == 192
    assert info["torque"]["rate"]["mean"] == pytest.approx(1 / 12)
    assert info["speed"]["changes"] == 0
    assert info["regret"]["mean"] == pytest.approx(3 / 16)
    fine[0]["id"] = "resolution.0003"
    with pytest.raises(ValueError, match="Unmatched"):
        reader.resolution(db)


def test_same_installation_difference_in_differences():
    # The extra site in the main panel reverses the ranking across all three seeds.
    all_pass = [1] * 8
    never = [0] * 8
    one_failure = [0] + [1] * 7

    def game(a, b):
        acts = {key: dict(action=int(key[0] != "league")) for key in reader.KEYS}
        return dict(passed=[a, b] + [never] * 4), acts

    x = game(all_pass, one_failure)
    y = game(never, all_pass)
    z = game(one_failure, all_pass)
    data = reader.repeats(dict(test=[x, y], refine=[x], endurance=[z, y]))
    assert data["matched_sites"] == 1
    assert data["survivors"]["league"] == [[]] * 3
    assert data["survivors"]["supervised"] == [[]] * 3
    main, fine, long = [group["league-supervised"] for group in data["comparisons"].values()]
    assert main["gap"]["mean"] == (9 / 16 - 1) / 2
    assert fine["gap"]["mean"] == fine["original"]["mean"] == 9 / 16
    assert fine["shift"] == dict(mean=0, low=0, high=0)
    assert long["shift"]["mean"] == -9 / 16
    assert (long["better"], long["worse"], long["tied"]) == (0, 2, 0)
    data = reader.repeats(dict(test=[x, y], refine=[x], endurance=[x, y]))
    assert data["survivors"]["league"] == [[0]] * 3
