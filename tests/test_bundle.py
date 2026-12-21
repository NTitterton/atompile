from copy import deepcopy

import pytest

from atompile.fetch import atomic_json
from nanollm.posttrain import bundle


def test_cached_and_matched_inputs_reject_overlaps_and_swaps():
    source = [{"sha256": str(i), "rows": i} for i in (1, 2)]
    deep = [dict(recipe=dict(input_sha256=t["sha256"]), rows=t["rows"], tokens=42) for t in source]
    shallow = [dict(input=t["sha256"], rows=t["rows"], tokens=42) for t in reversed(source)]
    expected = dict(examples=3, prompt_tokens=84, files=2)
    assert bundle.exposure(deep, source) == expected
    assert bundle.exposure(shallow, source, projection=True) == expected
    for cases in [deep[:1], [deep[0]] * 2, [*deep, *deep]]:
        with pytest.raises(ValueError, match="Cache"):
            bundle.exposure(cases, source)
    with pytest.raises(ValueError, match="Cache"):
        bundle.exposure(deep, source[::-1][:1] * 2)
    with pytest.raises(ValueError, match="Cache"):
        bundle.exposure(deep * 2, source * 2)
    deep[0]["recipe"]["input_sha256"] = "swapped"
    with pytest.raises(ValueError, match="Cache"):
        bundle.exposure(deep, source)


def test_training_roles_and_held_out_test_denominators(tmp_path, monkeypatch):
    files = {}
    sets = {}
    for split in bundle.SPLITS:
        records = []
        for name in ("gear", "drive", "bearing", "trial_science", "continuation_science"):
            if name.endswith("_science"):
                if split == "play" or name == "trial_science" and split == "test":
                    continue
                path = f"data/{name}/{split}/{split}.parquet"
            else:
                path = f"data/design/{split}/{name}.parquet"
            files[path] = dict(sha256=path, rows=1)
            records.append(dict(recipe=dict(input_sha256=path), rows=1, tokens=80))
        sets[split] = records
    assert len(bundle.sources(files, "train", projection=True)) == 3
    assert len(bundle.sources(files, "test")) == 4
    choice = dict(comparison="123", projection_sft="start")
    model = dict(
        task="placement", choice=choice, training=dict(rl=dict(epochs=6, duels=3 * 6 * 16))
    )
    atomic_json(tmp_path / "audit.json", model)
    test = dict(selection=choice, test_files=sets.pop("test"), count=4)
    atomic_json(tmp_path / "test.json", test)
    first = dict(**sets, comparison="123", origin="start", settings=dict(rl=dict(group=16)))
    for phase in ["sft", "rl"]:
        atomic_json(tmp_path / "training" / phase / "recipe.json", first)
    monkeypatch.setattr(bundle, "trial", lambda *_: {})
    _, observed, _ = bundle.placement(tmp_path, files)
    assert {k: v["examples"] for k, v in observed.items()} == dict(
        train=5, validation=5, play=3, test=4
    )
    wrong = deepcopy(first)
    wrong["play"][0] = wrong["validation"][0]
    atomic_json(tmp_path / "training/rl/recipe.json", wrong)
    with pytest.raises(ValueError, match="continuation"):
        bundle.placement(tmp_path, files)
    atomic_json(tmp_path / "training/rl/recipe.json", first)
    atomic_json(tmp_path / "test.json", {**test, "count": 5})
    with pytest.raises(ValueError, match="Incomplete"):
        bundle.placement(tmp_path, files)


def test_project_counts_all_fitted_epochs_once(tmp_path):
    folder = tmp_path / "nanollm-commission/training"
    counts = dict(updates=1, tokens=80, duels=0)
    games = dict(counts, duels=16)
    entries = [
        dict(name="parent"),
        dict(name="sft-1", training=counts),
        dict(name="sft-2", training=counts),
        dict(name="rl-1", training=games),
    ]
    atomic_json(folder / "commission.json", dict(sft=dict(epochs=2), rl=dict(epochs=1)))
    atomic_json(folder / "fit.json", dict(history=entries))
    totals = dict(updates=3, tokens=240, duels=16)
    models = dict(
        placement=dict(selected="sft", training=dict(sft=counts, rl=games)),
        commission=dict(selected="parent", training=totals),
    )
    actual = bundle.optimization(tmp_path, models)
    assert actual["combined"] == dict(updates=5, tokens=400, duels=32)
    assert actual["sft"] == dict(updates=3, tokens=240, duels=0)
    assert actual["rl"] == dict(updates=2, tokens=160, duels=32)
    totals["duels"] = 32
    with pytest.raises(ValueError, match="totals"):
        bundle.optimization(tmp_path, models)
    entries[1], entries[2] = entries[2], entries[1]
    atomic_json(folder / "fit.json", dict(history=entries))
    with pytest.raises(ValueError, match="history"):
        bundle.optimization(tmp_path, models)
    with pytest.raises(ValueError, match="optimization"):
        bundle.optimization(tmp_path, dict(a=dict(training=dict(sft=games, rl=games))))
