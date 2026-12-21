"""Stage Full Turns as five linked Hugging Face configurations with verified inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import turn_store as store
from check_release import verify_files

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import kinetic
from nanollm.gears import turn_arrays as ta
from nanollm.posttrain.moving_arena import CENTER

menu = store.menu
panel = menu.panel
CARD = panel.BASE / "cards/full-turns.md"
FOLDER = Path("artifacts/experiments/full-turns")
NAME = "full-turns.json"
TABLES = ("prompts", "states", "short", "cycles", "motions")
INHERITED = ("catalog.json", "objects.csv", "Diamond_Machine_Parts.LICENSE")


def actions(states):
    token = states["roles"]["train"]["tokens"]
    if (
        len(set(token)) != ta.N
        or any(r["tokens"] != token for r in states["roles"].values())
        or any(15 * int(x) + 3 * int(y) + int(z) != i for i, (x, y, z) in enumerate(ta.CODES))
        or kinetic.OFFSETS[:, CENTER].tolist() != [0, 0, 0, 0]
    ):
        raise ValueError("Changed vocabulary or placement order")
    return dict(
        codes=list(ta.CODES),
        tokens=token,
        clock=list(kinetic.CLOCKS),
        layout="arrays index action first, condition second, starting at zero",
        span_step_angstrom={"P6-P6": 0.15, "other": 0.25},
        short=dict(
            center=CENTER,
            offsets=kinetic.OFFSETS.T.tolist(),
            order=["span_steps", "axial_angstrom", "load_index_increment", "switch_pitch"],
            loads_pn_nm=list(kinetic.LOADS),
            pitch_ps=list(kinetic.SPEEDS),
            dt_ps=kinetic.DT,
            pitches=kinetic.PITCHES,
            league=dict(center=0.25, mean=0.25, worst=0.5),
            goals=list(kinetic.GOALS),
            weights=kinetic.WEIGHTS.tolist(),
        ),
        cycles=dict(
            names=list(ta.CASES),
            cases=menu.settings()[1]["cases"],
            dt_ps=menu.settings()[0]["step_ps"],
            motion_table=dict(train="train", play="train", validation="validation", test="test"),
        ),
        gates=dict(
            completion="completed",
            max_energy_error_fraction=0.005,
            min_delivery=0,
            max_delivery="1 + 2 * energy_error_fraction + 1e-8",
            min_r_over_sigma=0.68,
            max_peak_reaction_nn="support in the request",
            max_abs_ratio_error=0.05,
            max_peak_phase_teeth=0.3,
        ),
        units=dict(
            span="angstrom",
            axial="angstrom",
            time="ps",
            torque="pN nm",
            reaction="nN",
            energy="eV",
            phase="teeth",
        ),
    )


def sources(folder):
    return [
        store.POLICY,
        menu.CONFIG,
        menu.rt.CFG,
        store.sim.RECEIPT,
        *(folder / f"full-{k}.json" for k in ["states", "short", *menu.SPLITS]),
    ]


def files(reports, cache):
    """Require the pinned physical and observation records for every table."""
    store.settings()
    assigned = {}
    for k in ("states", "short", *menu.SPLITS):
        path = reports / f"full-{k}.json"
        doc = panel.read(path)
        if doc["protocol"] != digest(store.POLICY):
            raise ValueError("Inconsistent experiment")
        if k in ("states", "short"):
            if (
                digest(path) != digest(cache / (k + ".json"))
                or doc["arrays"] != digest(Path(ta.__file__))
                or doc["script"] != digest(Path(__file__).with_name("turn_inputs.py"))
                or set(doc["roles"]) != set(ta.ROLES)
            ):
                raise ValueError("Different observation tables")
            for role, item in doc["roles"].items():
                for name in ("prompts", "states") if k == "states" else ("short",):
                    assigned[name, role] = item[name]
        else:
            if (
                doc["plan"]["schedule"] != store.sim.PIN
                or doc["plan"]["split"] != k
                or doc["script"] != digest(Path(__file__).with_name("turn_labels.py"))
                or set(doc["roles"]) != set(menu.ROLES[k])
            ):
                raise ValueError("Incompatible simulations")
            assigned["motions", k] = doc["motions"]
            for role, item in doc["roles"].items():
                assigned["cycles", role] = item["cycles"]
    for role in ta.ROLES:
        entries = [assigned[n, role] for n in TABLES[:-1]]
        if len({r["order"] for r in entries}) != 1 or any(
            r["rows"] != ta.SIZES[role] for r in entries
        ):
            raise ValueError("Misaligned request tables")
    for (name, role), item in sorted(assigned.items()):
        path = store.path(cache, role, name)
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError("Changed cached table")
        yield name, role, path, item


def describe(folder, pin):
    data = verify_files(folder, pin)
    expected = {name: dict(ta.SIZES) for name in TABLES[:-1]}
    expected["motions"] = menu.settings()[0]["motions"]
    if data["counts"] != expected:
        raise ValueError("Unexpected Full Turns table sizes")
    root = Snapshot(folder, sha256=pin)
    for role in ta.ROLES:
        for name in ("short", "cycles"):
            game = ta.Game.open(root, role, horizon=name)
            game.match(0, "220", "000")
    size = [x.stat().st_size for x in folder.rglob("*") if x.is_file()]
    return dict(
        sha256=pin,
        files=len(size),
        bytes=sum(size),
        counts=expected,
        schedule=store.sim.PIN,
        machines=menu.settings()[0]["machines"],
    )


def publish(a):
    dest = a.out.resolve()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError(a.out)
    dest.parent.mkdir(exist_ok=True, parents=True)
    origin = Snapshot(a.machines, sha256=menu.settings()[0]["machines"])
    states = store.report(a.cache, "states")
    revision = {r["source"]["recipe"]["revision"] for r in states["roles"].values()}
    if len(revision) != 1 or origin.sha256 != states["machines"]:
        raise ValueError("Inconsistent input provenance")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        release = Package(scratch / "dataset", link_large=False)
        for name, role, path, proof in files(a.reports, a.cache):
            release.table(
                name,
                role,
                path,
                key="part-00000.parquet",
                rows=proof["rows"],
                sha256=proof["sha256"],
            )
        for name in INHERITED:
            key = "provenance/" + name
            release.add(
                referenced(origin.root, origin.files, key), key, sha256=origin.files[key]["sha256"]
            )
        layout = scratch / "actions.json"
        atomic_json(layout, actions(states))
        for path in [layout, *sources(a.reports)]:
            release.add(path, "provenance/" + path.name)
        release.finish(
            CARD,
            "AtomPile Full Turns",
            "prompts",
            dict(REVISION=next(iter(revision)), MACHINES=origin.sha256, SCHEDULE=store.sim.PIN),
        )
        receipt = describe(release.path, digest(release.path / "manifest.json"))
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(dest)
        release.path.rename(dest)
    panel.source.write_once(a.reports / NAME, receipt)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FOLDER)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=menu.REPORTS)
    p.add_argument("--machines", type=Path, default=menu.MACHINES)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    pa.set_cpu_count(1)
    if args.verify:
        proof = panel.read(args.reports / NAME)
        if proof != describe(args.out, proof["sha256"]):
            raise ValueError("Changed archive")
    else:
        proof = publish(args)
    print(proof["sha256"], proof["bytes"], "bytes", proof["files"], "files")
