"""Check that matched science groups stay balanced, private, portable and answerable."""

import importlib
import itertools
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import exam, grade, science_rules, tasks
from atompile.release import Package


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("match_questions"), importlib.import_module("check_matched")


def test_pack_is_maximal_and_distinct(modules):
    make, _ = modules
    for counts in itertools.product(range(5), repeat=5):
        labels = [i for i, n in enumerate(counts) for _ in range(n)]
        items = [(j, label, j) for j, label in enumerate(labels)]
        groups = list(make.pack(items, 4))
        assert list(make.pack(list(reversed(items)), 4)) == groups
        assert len({i for g in groups for i in g.values()}) == 4 * len(groups)
        assert all(labels[i] == label for g in groups for label, i in g.items())
        # k groups of four need 4k members, at most k from each distinct target.
        k = len(groups) + 1
        assert sum(min(n, k) for n in counts) < 4 * k


def cases():
    group = next(
        "composition/C" + str(i)
        for i in range(200)
        if tasks.split_for("composition/C" + str(i)) == "test"
    )
    for t, opts in [
        ("species", ["C", "F", "H", "O"]),
        ("force", ["+x", "-x", "+y", "-y", "+z", "-z"]),
        ("population", ["side A", "side B"]),
    ]:
        letters = tuple("ABCDEF"[: len(opts)])
        for i, answer in enumerate(letters):
            if t == "population":
                body = "Compare two charges"
                names = [f"C near C {2 + i:.2f}", "C near H 1.10"]
            else:
                body = f"{t}\nNearest offsets in Å\nH 0.000 {1 + i / 10:.3f} 0.000\nC 0.000 0.000 2.000"
                names = opts
            choices = "  ".join(f"{a} {b}" for a, b in zip(letters, names, strict=True))
            prompt = f"{body}\n{choices}\nReturn one letter."
            yield tasks.Example("test", group, t, "tiny", "archive", (i,), prompt, letters, answer)


def test_new_menu_preserves_element_and_changes_hash(modules):
    make, check = modules
    q = next(cases())
    r = make.replace_menu(q, ["H", "O", "C", "F"], "C")
    assert r.answer == "C" and r.id != q.id
    with pytest.raises(ValueError):
        make.replace_menu(q, ["H", "O", "C", "F"], "O")
    with pytest.raises(ValueError, match="incomplete"):
        check.block([(q, "B")])


def test_verification_catches_changed_neighbor_or_action(modules):
    from dataclasses import replace

    make, check = modules
    for task, g in itertools.groupby(cases(), key=lambda x: x.task):
        group = list(g)
        first = group[0]
        assert check.block([(q, "A") for q in group]) == task
        assert (
            len(
                {
                    make.signature(
                        task,
                        q.source,
                        science_rules.parts(q.prompt)[0],
                        science_rules.parts(q.prompt)[2],
                    )
                    for q in group
                }
            )
            == 1
        )
        if task == "force":
            new = replace(first, prompt=first.prompt.replace("H 0.000 1.000", "H 0.000 -1.000"))
        elif task == "species":
            new = replace(first, prompt=first.prompt.replace("H 0.000", "N 0.000"))
        else:
            new = replace(first, prompt=first.prompt.replace("C near C", "C near N"))
        with pytest.raises(ValueError):
            check.block([(q, "A") for q in [new, *group[1:]]])
        with pytest.raises(ValueError):
            check.block([(q, "A") for q in [replace(first, answer="B"), *group[1:]]])


def snapshot(root, make, bad):
    dest = root / "subset"
    pkg = Package(dest)
    questions = []
    keys = []
    for i, q in enumerate(cases()):
        questions.append(
            dict(
                id=q.id,
                task=q.task,
                prompt=[dict(role="user", content=q.prompt)],
                choices=list(q.actions),
            )
        )
        keys.append(
            dict(
                id=q.id,
                task=q.task,
                answer=q.answer,
                block=q.task,
                group=q.group,
                source=q.source,
                object=q.object,
                source_row=i,
                parent_id=q.id,
                parent_row=i,
                details="{}",
                referenced=False,
                corrected=False,
            )
        )
    if bad:
        keys[-1]["answer"] = "A"
    for name, rows in (("matched_questions", questions), ("matched_keys", keys)):
        path = root / (name + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows, schema=make.SCHEMA[name]), path)
        pkg.table(name, "test", path)
    text = root / "note.md"
    text.write_text("{{COUNTS}}\n")
    for name in grade.PAPERS:
        pkg.add(text, "provenance/" + name)
    pkg.finish(text, "Demo", "matched_questions", {})
    return dest


@pytest.mark.parametrize("bad", [True, False])
def test_standard_exam_output(tmp_path, modules, bad):
    make, _ = modules
    source = snapshot(tmp_path, make, bad)
    dest = tmp_path / "exam"
    if bad:
        with pytest.raises(ValueError, match="Incomplete matched"):
            exam.create(source, dest, split="test")
        assert not dest.exists()
        return
    receipt = exam.create(source, dest, split="test")
    assert receipt["sections"] == {"science": 12}
    f = tmp_path / "responses.jsonl"
    counts = json.loads(Path("reports/science-priors.json").read_bytes())["counts"]
    items = (dest / "prompts.jsonl").read_text().splitlines()
    for item in items:
        assert set(json.loads(item)) == {"id", "task", "section", "choices", "prompt"}
    f.write_text("\n".join(map(json.dumps, science_rules.answer(items, counts))) + "\n")
    score = grade.score(dest, f, sha256=receipt["sha256"])
    assert score["invalid"] == 0
    assert {t: r["correct"] for t, r in score["science"]["tasks"].items()} == dict(
        species=1, force=1, population=1
    )


def test_experiment_records():
    info, audit, physics = [
        json.loads(Path("reports", name + ".json").read_bytes())
        for name in ("matched", "matched-audit", "matched-physics")
    ]
    assert info["sha256"] == audit["sha256"] == physics["sha256"]
    assert audit["parent"] == info["config"]["parent"] == physics["parent"]
    assert physics["questions"] == audit["source_rows"] == info["rows"] == 129210
    assert sum(v["referenced"] for v in info["partitions"].values()) == physics["alignment"] == 1518
    assert sum(v["corrected"] for v in info["partitions"].values()) == 332
    for split, result in audit["splits"].items():
        section = info["partitions"][split]
        assert section["rows"] == result["questions"] == sum(physics["by_split"][split].values())
        for t, count in result["blocks"].items():
            assert set(result["answers"][t].values()) == {count}
            assert result["controls"][t] == count
            assert physics["by_split"][split][t] == section["counts"][t]["kept"]


def test_charge_swap_and_force_alignment(modules):
    nn = importlib.import_module("matched_neighbors")
    np = nn.np
    dist = nn.charge(["C near O 2.00 H 2.10", "C near Si 2.13"])
    assert dist.shape == (2, 5) and dist[0, 1] == 2.1 and dist[1, 1] == 0
    q = np.eye(3)
    turn = q[[1, 2, 0]]
    assert nn.carry(q, turn, 0) == (2, 3)
    assert nn.carry(q, -turn, 1) == (2, 3)
    assert nn.carry(q[:1], turn[:1], 0) == (2, 1)
    assert nn.carry(q[:1], turn[:1], 2) == (0, 1)
    body = "Q\nNearest offsets in Å\nC 1.000 2.000 3.000\nH 2.300 3.000 4.000"
    v, x = nn.site(body)
    assert v.shape == (36,) and x.shape == (9, 3)
    other = nn.pdist(x @ turn)
    assert v == pytest.approx(other)


def test_training_predictions_use_public_questions_only(modules):
    nn = importlib.import_module("matched_neighbors")
    q = next(cases())
    public, _ = exam._question("science", q.task, q.group, q.prompt, q.actions)
    v, _ = nn.site(q.prompt.rsplit("\n", 2)[0])
    database = nn.Bank(
        ["one", "two", "three"], nn.np.array([v, v + 1, v + 1]), None, nn.np.array(["Na", "F", "C"])
    )
    prediction, details = nn.predict(public, {"species": database})
    assert prediction == "B" and details["uid"] == "two" and set(details["missing"]) == {"H", "O"}
    with pytest.raises(ValueError):
        nn.predict(dict(public, group="test"), {"species": database})


def test_distance_tie_uses_printed_precision(modules):
    nn = importlib.import_module("matched_neighbors")
    np = nn.np
    query = np.array([0.1, 0.3])
    # Equal Euclidean distances, with one apparent last-bit advantage.
    d = np.array([0.08 + 1e-16, 0.08])
    bank = np.array([[0.3, 0.5], [0.3, 0.1]])
    assert nn.nearest(d, query, bank, "population") == 0
    assert nn.nearest(d, query, bank, "species") == 0
    assert nn.nearest(d, query, bank, "force") == 0
    d = np.array([0.08, 0.04])
    assert nn.nearest(d, query, np.array([[0.3, 0.5], [0.3, 0.3]]), "species") == 1


def test_retrieval_report():
    root = Path("reports")
    r = json.loads((root / "matched-neighbors.json").read_bytes())
    from atompile.fetch import digest

    assert r["script"] == digest(Path("scripts/matched_neighbors.py"))
    assert r["config"] == digest(Path("configs/matched-neighbors.json"))
    for split in ("validation", "test"):
        section = r[split]
        for task, stats in section["tasks"].items():
            entries = [s for s in section["by_source"] if s["task"] == task]
            assert stats["correct"] == sum(
                int(i) * k for i, k in stats["blocks_by_correct"].items()
            )
            for key in ("questions", "correct"):
                assert (
                    sum(s[key] for s in entries)
                    == section["score"]["science"]["tasks"][task][key]
                    == stats[key]
                )
    assert len(r["test"]["exact"]) == 4
    assert all(not q["correct"] for q in r["test"]["exact"])


def test_public_training_gallery(modules):
    view = importlib.import_module("matched_view")
    html = view.OUTPUT.read_text()
    before, after = view.TEMPLATE.read_text().split(view.MARK)
    assert html.startswith(before) and html.endswith(after)
    info = json.loads(html[len(before) : -len(after)])
    meta = json.loads(Path("reports/matched.json").read_bytes())
    train = meta["partitions"]["train"]
    assert info["sha256"] == meta["sha256"]
    seen = set()
    ids = set()
    for t, samples in info["samples"].items():
        assert len(samples) == len(train["sources"][t])
        assert {r["name"] for r in samples} == train["sources"][t].keys()
        for batch in samples:
            members = batch["members"]
            assert sum(r["pick"] == r["answer"] for r in members) == 1
            assert len({r["pick"] for r in members}) == 1
            if t != "population":
                assert batch["view"] == view.angles(members)
            for r in members:
                idx = r["matched"]
                assert 0 <= idx < train["rows"] and idx not in seen
                assert tasks.fingerprint(r["prompt"]) == r["id"] and r["id"] not in ids
                seen.add(idx)
                ids.add(r["id"])
    assert len(seen) == 234 and len(html.encode()) < 1_000_000
    assert "script src=" not in html and "fetch(" not in html
