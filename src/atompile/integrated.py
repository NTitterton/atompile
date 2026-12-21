"""Portable third-stage decisions and trials linked to held-out revision requests."""

from __future__ import annotations

import math
import tempfile
from itertools import zip_longest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import moving, retrofit, transfer
from nanollm.revision import integrated as game

from .fetch import atomic_json, digest
from .retrofit import SCHEMA, measurements

TABLE = "integrated_drives"
FILES = ("study.json", "fields.json", "locked.json", "report.json")
PARAMETERS = (
    "clock",
    "span_angstrom",
    "axial_angstrom",
    "pitch_ps",
    "load_pn_nm",
    "requested_pitches",
    "dt_ps",
    "cold_start",
    "sigma_multiplier",
)
STATUS = ("status", "steps", "admissible", "accurate", "utility")


def restore(plan, rows):
    """Restore the original mechanical result, including why initialization failed."""
    index = {r["id"]: i for i, r in enumerate(plan["requests"])}
    panels = {"short": {}, "cycle": {}}
    names = {}
    for r in rows:
        if (
            r["id"] not in index
            or r["panel"] not in panels
            or r["split"] != "test"
            or r["action"] not in game.GEAR_ACTIONS
        ):
            raise ValueError("Unexpected integrated trial")
        i = index[r["id"]]
        cuts = r["driver_edit"], r["follower_edit"]
        key = i, r["action"], cuts
        data = panels[r["panel"]].setdefault(key, {})
        if r["case"] in data:
            raise ValueError("Repeated integrated trial")
        result = {k: r[k] for k in STATUS}
        if r["status"] == "unseated":
            result["reason"] = r["reason"]
        else:
            if key not in names:
                names[key] = retrofit.mesh(plan["requests"][i]["brief"]["mesh"], cuts).key
            result.update(mesh=names[key], **{k: r[k] for k in PARAMETERS + moving.METRICS})
        data[r["case"]] = result
    return panels["short"], panels["cycle"]


def validate_panel(plan, group, controls, short, receipt):
    if (
        set(group) != set(controls)
        or len(group) != receipt["configurations"]
        or sum(map(len, group.values())) != receipt["simulations"]
        or sum(r["steps"] for cases in group.values() for r in cases.values()) != receipt["steps"]
    ):
        raise ValueError("Different trials, step counts or designs")
    for (i, action, cuts), records in group.items():
        retrofit.simulate(plan, plan["requests"][i], action, cuts, short, existing=records)


def rows(plan, arms, choices, short, long):
    yield from measurements(plan, game.assign(arms, short=True), short, True)
    yield from measurements(plan, game.assign(choices, short=False), long, False)


def same(x, y):
    """Allow reduction-order noise in bootstrap statistics only."""
    if isinstance(x, dict):
        return isinstance(y, dict) and set(x) == set(y) and all(same(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return (
            isinstance(y, list)
            and len(x) == len(y)
            and all(same(a, b) for a, b in zip(x, y, strict=True))
        )
    if isinstance(x, float):
        return type(y) is float and math.isclose(x, y, rel_tol=1e-13, abs_tol=1e-13)
    return type(x) is type(y) and x == y


def check(folder, parent):
    files = transfer.read(folder / "manifest.json")
    if set(files) != set(FILES) | {"trials.parquet"} or any(
        digest(folder / k) != v for k, v in files.items()
    ):
        raise ValueError("Integrated table or receipts changed")
    plan = transfer.read(parent)
    recipe, fields, lock, report = [transfer.read(folder / f) for f in FILES]
    if (
        recipe != game.prepare(transfer.read(game.CONFIG), plan, digest(parent), recipe["adapter"])
        or set(recipe["adapter"])
        != {"model", "revision", "adapter_sha256", "weights_sha256", "checkpoint"}
        or report["parent"] != digest(parent)
        or report["study"] != files["study.json"]
        or report["lock"] != files["locked.json"]
        or report["short"] != lock["short"]
        or report["short"]["build"] != report["cycles"]["build"]
    ):
        raise ValueError("Integrated study disagrees with its parent or selection")
    table = pq.read_table(folder / "trials.parquet")
    if not table.schema.equals(SCHEMA):
        raise ValueError("Wrong integrated trial schema")
    records = table.to_pylist()
    short, long = restore(plan, records)
    ranks = game.rankings(plan, recipe, short, fields)
    arms = game.proposals(recipe, ranks)
    validate_panel(plan, short, game.assign(arms, short=True), True, report["short"])
    choices = game.pick(arms, short)
    if lock != game.lock(recipe, choices, arms, ranks, report["short"], fields):
        raise ValueError("Changed candidate ranking or selected design")
    validate_panel(plan, long, game.assign(choices, short=False), False, report["cycles"])
    for a, b in zip_longest(records, rows(plan, arms, choices, short, long)):
        if a != b:
            raise ValueError("Inconsistent integrated geometry, case order or policy")
    if not same(report["results"], game.summarize(plan, recipe, choices, short, long)):
        raise ValueError("Integrated outcomes do not match the stored trials")
    return files, table.num_rows


def build(
    dest,
    plan,
    recipe,
    fields,
    lock,
    short,
    long,
    report,
    *,
    parent=game.outcomes.CYCLES / "recipe.json",
):
    if dest.exists():
        raise FileExistsError(dest)
    if plan != transfer.read(parent):
        raise ValueError("Expected the original revision cycle plan")
    arms = game.proposals(recipe, game.rankings(plan, recipe, short, fields))
    choices = game.pick(arms, short)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        for filename, value in zip(FILES, (recipe, fields, lock, report), strict=True):
            atomic_json(folder / filename, value)
        table = pa.Table.from_pylist(list(rows(plan, arms, choices, short, long)), schema=SCHEMA)
        pq.write_table(table, folder / "trials.parquet", compression="zstd")
        atomic_json(folder / "manifest.json", {p.name: digest(p) for p in sorted(folder.iterdir())})
        check(folder, parent)
        folder.rename(dest)


def add_release(pkg, folder):
    parent = pkg.path / "provenance/revision/plan.json"
    if not parent.is_file():
        raise ValueError("Include the corresponding revision decisions")
    files, n = check(folder, parent)
    prefix = "provenance/integrated/"
    pkg.add(folder / "manifest.json", prefix + "manifest.json")
    for name in FILES:
        pkg.add(folder / name, prefix + name, sha256=files[name])
    pkg.table(TABLE, "test", folder / "trials.parquet", rows=n, sha256=files["trials.parquet"])
