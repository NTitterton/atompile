"""Check training traces, archive layout and the exact float32 readouts."""

from pathlib import Path

import pytest
import torch

from nanollm.posttrain.encode import save
from nanollm.workshop import preserve_package as pkg


def test_architecture():
    train = pkg.fit.read(pkg.io.FIT)
    config = pkg.architecture(train, "test")
    assert config["protocol"] == pkg.io.PIN
    assert len(config["markers"]) == 17
    assert config["tokens"] == train["run"]["prefix_plan"]["tokens"]["vocabulary"]
    assert config["coefficient_scale"] == 100_000_000
    assert config["prefix_batch"] == 4 and config["final_batch"] == 16
    assert config["paths"]["2731503-league"] == "."
    assert len(set(pkg.sh.adapter_hashes(train).values())) == 12
    assert len(config["query_offsets"]) == 17


def test_layout():
    files = {
        *pkg.sources(),
        "architecture.json",
        "example.json",
        "questions.json",
        "transitions.json",
    }
    entries = dict(pkg.extras(Path("models"), Path("fixed")))
    assert len(entries) == 10
    files.update(map(str, entries.values()))
    for seed, role, where in pkg.options():
        target = pkg.weights(Path("."), seed, role)
        assert target.parent == Path(where)
        files.update((str(target), str(target.parent / "adapter_config.json")))
    for case in pkg.layout.CASES:
        for j in range(pkg.layout.CHUNKS):
            files.add(str(pkg.path(Path("."), case, j)))
    assert files == pkg.integrity.head_files(pkg.integrity.PRESERVE_PLAYERS)
    with pytest.raises(ValueError):
        pkg.weights(Path("."), 0, "fixed")


def test_scores(tmp_path):
    folder = tmp_path / "sample"
    (folder / "logits").mkdir(parents=True)
    rng = torch.Generator().manual_seed(128)
    for case, j in [("observed", 0), ("fixed", 2)]:
        names = pkg.api.FIXED if case == "fixed" else pkg.api.SCORES

        def size(k, case=case):
            return pkg.c.dims(k) if case != "fixed" else (72 if k == "base" else 64)

        raw = {
            k: torch.randn((pkg.c.WIDTH, size(k)), generator=rng, dtype=torch.float32)
            for k in names
        }
        save(raw, pkg.path(folder, case, j))
        data = {k: v.tolist() for k, v in raw.items() if not k.startswith("old-")}
        n, length = pkg.check_values(folder, case, j, data)
        assert n == (13 if case == "observed" else 4) * pkg.c.WIDTH
        assert length == (672 if case == "observed" else 264) * pkg.c.WIDTH
        data["base"][0][0] += 1.0
        with pytest.raises(ValueError):
            pkg.check_values(folder, case, j, data)


def test_gear_inputs():
    path = pkg.fit.read(pkg.io.PLAN)
    requests = pkg.fit.read(pkg.io.INIT)
    panel, _, initial = pkg.p.trials.archive("initial", pkg.digest(pkg.io.PLAN), None, "check")
    assert panel == path
    records = [
        pkg.ui.question(w, i[0].pack()[0]) for w, i in zip(path["drafts"], initial, strict=True)
    ]
    for case in pkg.ui.CASES:
        actual = [r["prompt"] for r in pkg.player.api_bank(records, case)]
        if case == "explicit":
            expected = [pkg.api.wording.revise(q["prompt"]) for q in records]
            assert actual == expected
        else:
            assert (
                pkg.g.stamp(actual)
                == requests["prompts"]["observed" if case == "observed" else "swapped"]
            )


@pytest.mark.skipif(not pkg.api.wording.PICKS.exists(), reason="Wait for all three submissions")
def test_saved_inputs(tmp_path):
    notes = {}
    for case, key in zip(pkg.layout.CASES, pkg.layout.BALLOTS, strict=True):
        notes[case] = pkg.fit.read(pkg.sources()[key])
    panel, _, rows = pkg.p.trials.archive("initial", pkg.digest(pkg.io.PLAN), None, "check")
    store = [pkg.ui.question(w, v[0].pack()[0]) for w, v in zip(panel["drafts"], rows, strict=True)]
    path = tmp_path / "questions.json"
    pkg.atomic_json(path, store)
    for key in ("inputs.json", "measurements.json"):
        pkg.copy_one(pkg.sources()[key], tmp_path / key)
    assert not (tmp_path / "logits").exists()
    for case, note in notes.items():
        for i in range(pkg.layout.CHUNKS):
            row = note["runs"][0][pkg.layout.key(case, i)]
            assert row["prefix"]["plan"]["part"]["group"] == row["group"]
    store[0]["initial"] += 1
    pkg.atomic_json(path, store)
    with pytest.raises(ValueError):
        pkg.layout.cases(tmp_path, notes)
