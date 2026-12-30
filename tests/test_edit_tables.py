from __future__ import annotations

from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import assemblies, edits
from atompile.fetch import atomic_json, digest
from nanollm import edit_repeat as repeat
from nanollm.gears.tournament import fingerprint
from nanollm.library import physical
from nanollm.synthesis import space


def test_original_dataset_when_available(tmp_path):
    if not (edits.OLD / "scores.json").exists():
        pytest.skip("Requires the original exposure study and assembly tables")
    info = edits.build(dest=tmp_path / "edits", original=True)
    assert info["files"]["assembly_edits-test.parquet"]["rows"] == 2304
    assert info["files"]["assembly_edit_fields-test.parquet"]["rows"] == 192


def write_table(root, kind, rows, schema=None):
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), root / (kind + "-test.parquet"))


def write_parts(root):
    rows = [
        dict(part=p, teeth=int(p[1:]), edit=i, atomic_numbers=[6] * (48 - i))
        for p in ("S8", "S16")
        for i in range(44)
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "assembly_parts-reference.parquet")


def fake_results(cfg, i, q, moves):
    unseated = dict(
        steps=0, utility=-1.0, status="unseated", reason="test", admissible=False, accurate=False
    )
    return dict(
        index=i,
        request=q.record(),
        conditions=space.stresses(cfg, q, "test", i),
        attempts=[dict(program=p, utility=-1.0, outcomes=[unseated] * 4) for p in moves],
    )


def setup(root, assembly, library):
    assembly.mkdir()
    root.mkdir()
    library.mkdir()
    write_parts(assembly)
    atomic_json(assembly / "inputs/locked.json", {})
    alt = {k: dict(sha256=fingerprint(k)) for k in ("supervised", "self_play")}
    atomic_json(
        assembly / "manifest.json",
        dict(settings=physical.read(physical.PREVIOUS), decision=dict(alternatives=alt)),
    )
    cfg = physical.read(physical.PLAN)
    domain = edits.Dimensions(assembly)
    raw = []
    prompts = []
    reqs = repeat.requests()
    for i, q in enumerate(reqs):
        menus = domain.choices(q.window.pair)
        scores = [np.full(len(menu), -np.log(len(menu))).tolist() for menu in menus]
        raw.append(dict(request=q.record(), supervised=scores, self_play=scores))
        prompts.append(
            dict(
                **assemblies.keys("test", q),
                ordinal=i,
                legal_codes=[[f"{k}{v:02d}" for v in a] for k, a in enumerate(menus)],
            )
        )
    write_table(library, "library_prompts", prompts)
    choices = repeat.targets(domain, reqs, raw, fresh=True)
    parity = [dict(relative_error=0)]
    lock = dict(m="synthetic")
    source = dict(config=cfg, lock=lock, scores=fingerprint(raw), parity=edits.archived_sha(parity))
    atomic_json(library / "forecast.json", source)
    lineage = dict(
        plan=digest(repeat.PLAN),
        assembly=digest(assembly / "inputs/locked.json"),
        library=edits.archived_sha(lock),
        source=digest(library / "forecast.json"),
        parent_scores=source["scores"],
    )
    atomic_json(
        root / "predictions.json", dict(values=raw, targets=choices, lineage=lineage, parity=parity)
    )
    predictions = digest(root / "predictions.json")
    physical_count = 0
    rows = []
    reference = []
    scores = []
    for i, (q, p) in enumerate(zip(reqs, choices, strict=True)):
        row = fake_results(cfg, i, q, p)
        rows.append(row)
        physical_count += 4 * len({tuple(m) for m in p})
        for j, method in enumerate(("original", "adjusted")):
            candidate = 16 + j
            scores.append(
                dict(request_id=prompts[i]["request_id"], candidate=candidate, chosen_by=[method])
            )
            reference.extend(
                assemblies.runs(
                    cfg,
                    domain,
                    "test",
                    q,
                    candidate,
                    row["attempts"][j],
                    "additional",
                    row["conditions"],
                )
            )
    write_table(library, "library_motion", reference, assemblies.MEASUREMENT)
    write_table(library, "library_scores", scores)
    files = {}
    for first in range(0, 128, 4):
        name = f"block-{first:04d}.json"
        block = rows[first : first + 4]
        signature = fingerprint(
            dict(
                predictions=predictions,
                indices=list(range(first, first + 4)),
                programs=choices[first : first + 4],
            )
        )
        atomic_json(root / name, dict(inputs=signature, rows=block, sha256=fingerprint(block)))
        files[name] = digest(root / name)
    report = dict(
        predictions=predictions,
        files=files,
        physical=physical_count,
        steps=0,
        plan=physical.read(repeat.PLAN),
        results=repeat.stats(domain, cfg, reqs, rows),
    )
    atomic_json(root / "report.json", report)
    return reference


def test_reselects_all_six_programs_and_matches_independent_controls(tmp_path):
    root = tmp_path / "fresh"
    assembly = tmp_path / "a"
    library = tmp_path / "b"
    controls = setup(root, assembly, library)
    result = edits.panel(root, assembly, library, "fresh")
    assert len(result["assembly_edit_fields"]) == 256
    assert len(result["assembly_edits"]) == 3072
    assert sum(v["admissible"] for v in result["assembly_edits"]) == 0
    for k, table in result.items():
        assert pa.Table.from_pylist(table, schema=edits.SCHEMAS[k]).to_pylist() == table
    changed = deepcopy(controls)
    changed[0]["span_angstrom"] += 0.01
    write_table(library, "library_motion", changed, assemblies.MEASUREMENT)
    with pytest.raises(ValueError, match="Independent control"):
        edits.panel(root, assembly, library, "fresh")
    p = root / "predictions.json"
    forecasts = physical.read(p)
    forecasts["values"][1]["supervised"][0][0] = -0.01
    atomic_json(p, forecasts)
    with pytest.raises(ValueError, match="forecasts"):
        edits.panel(root, assembly, library, "fresh")
