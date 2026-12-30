"""Extend the existing offline atlas with seven exact trims and their rigid launches."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest

if __package__:
    from . import exchange_drive as edit
    from . import gallery as atlas
    from . import gallery_motion as movie
    from . import trim_drive as trims
else:
    import exchange_drive as edit
    import gallery as atlas
    import gallery_motion as movie
    import trim_drive as trims

CONFIG = Path("configs/gallery-repairs.json")
PIN = "23f5dce73682e478aea98f3e671866b3c5b153cf832ea5ba70ebe5fe3e75684c"
PREFIX = b"window.nanoRepairs = "
OUTPUT = Path("site/repairs.js")
RECEIPT = Path("reports/gallery-repairs.json")
SOURCES = {"trim-drive": trims, "exchange-drive": edit}
encode = movie.encode
PARENT = edit.api.PARENT


def config():
    spec = edit.op.cycles.s.validate(CONFIG, PIN)
    movie.config()
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in spec["sources"].items()):
        raise ValueError("Different drawings or motion protocol")
    if (
        spec["parent"] != PARENT
        or set(spec["groups"]) != set(SOURCES)
        or sorted(spec["comparisons"]) != list(edit.api.NAMES[1:])
    ):
        raise ValueError("Unexpected gallery inventory")
    return spec


def inputs(kind, spec, simulate):
    data = (
        trims.prepare(simulate, spec["sources"][str(trims.bend.OUT)])
        if kind == trims.NAME
        else edit.prepare(simulate)
    )
    if sorted(data.meshes) != spec["groups"][kind] or data.record["positions"][0] != [0, 5, 5]:
        raise ValueError("Changed list of drawings or installation")
    return data


def capture():
    spec = config()
    clips = {}
    for key in SOURCES:
        x = inputs(key, spec, True)
        clips[key] = {}
        for k in sorted(x.meshes):
            clips[key][k] = {p: movie.launch(x, k, p) for p in movie.TRIALS}
            print(key, k, len(clips[key][k]), flush=True)
    return encode(dict(plan=PIN, groups=clips))


def mapping(original, part, numbers, indices):
    """Relate H16 carbon IDs to local follower indices. Ignore the new hydrogen caps."""
    kept = original.retained
    n = len(kept)
    if (
        kept.ndim != 1
        or np.any(np.diff(kept) <= 0)
        or len(indices) != len(numbers)
        or not np.array_equal(original.part.atoms.numbers, numbers)
        or not np.array_equal(original.part.atoms.xyz, part.atoms.xyz)
        or np.any(numbers[n:] != 1)
    ):
        raise ValueError("Unexpected ordering of sites")
    return {int(kept[i]): (i, indices[i]) for i in range(n) if numbers[i] == 6}


def exchange(parent, child, remove, fill):
    if not (
        len(remove) == len(fill) == len(set(remove)) == len(set(fill))
        and set(parent) - set(child) == set(remove)
        and set(child) - set(parent) == set(fill)
        and all(parent[k][1] == child[k][1] for k in parent.keys() & child.keys())
    ):
        raise ValueError("Moved a different set of atoms")
    return dict(
        parent=PARENT,
        removed=[dict(carbon=i, index=parent[i][0]) for i in remove],
        restored=[dict(carbon=i, index=child[i][0]) for i in fill],
    )


def geometry(spec, studies):
    raw = atlas.OUT.read_bytes()
    if not raw.startswith(atlas.PREFIX.encode()) or not raw.endswith(b";\n"):
        raise ValueError("Expected a gallery file")
    original = json.loads(raw[len(atlas.PREFIX) : -2])
    numbers = base64.b64decode(original["z"], validate=True)
    points = base64.b64decode(original["xyz"], validate=True)
    if len(points) != 24 * len(numbers):
        raise ValueError("Wrong starting table")
    sites = {(z, points[i * 24 : (i + 1) * 24]): i for i, z in enumerate(numbers)}
    start = len(sites)
    if start != len(numbers):
        raise ValueError("Duplicate source sites")
    _, body = edit.f.c.stock()
    levels = edit.plan.read(trims.bend.OUT)["results"] | edit.plan.read(edit.child.OUT)["results"]
    roster = edit.plan.read(edit.child.t.PLAN)["cases"][PARENT]["row"]
    records = {}
    local = {}
    for kind, x in studies.items():
        for name in sorted(x.meshes):
            row = x.record["drawings"][name]
            mesh = x.meshes[name]
            first, second = mesh.place(mesh.poses(0, 5, 81.5, -5.75))
            driver = atlas.part(sites, first.xyz, first.numbers, mesh.driver.bonds)
            follower = atlas.part(sites, second.xyz, second.numbers, mesh.follower.bonds)
            ids = np.frombuffer(
                base64.b64decode(follower["indices"], validate=True), "<u2"
            ).tolist()
            local[name] = mapping(body.build(row["removed"]), mesh.follower, second.numbers, ids)
            if (
                driver != original["driver"]
                or name in original["designs"]
                or name in records
                or driver["mass_mDa"] + follower["mass_mDa"] != levels[name]["mass_mDa"]
                or levels[name]["mass_mDa"] != row["mass_mDa"]
            ):
                raise ValueError("Wrong driver, label or mass")
            records[name] = dict(
                study="trim-service" if kind == trims.NAME else "exchange-drive",
                key=row["carbon_sha256"],
                teeth="963",
                mass_mDa=row["mass_mDa"],
                static=[atlas.table(levels[name])],
                follower=follower,
            )
    expected = set().union(*spec["groups"].values())
    if set(records) != expected or len({x["key"] for x in records.values()}) != 7:
        raise ValueError("Missing or repeated drawing")
    for name, i in spec["comparisons"].items():
        tag = studies[edit.NAME].record["drawings"][name]
        if i != tag["move"] or tag["parent"] != PARENT:
            raise ValueError("Mismatched exchange")
        remove, fill = edit.child.task.game.exchange(roster, i)
        records[name]["edit"] = exchange(local[PARENT], local[name], remove, fill)
    extra = list(sites)[start:]
    return dict(
        base=start,
        designs=records,
        z=atlas.pack([q[0] for q in extra], "u1"),
        xyz=base64.b64encode(b"".join(q[1] for q in extra)).decode("ascii"),
    )


def stamp(path):
    return encode(dict(plan=PIN, script=digest(Path(__file__)), sha256=digest(path)))


def finish(path, pins):
    spec = config()
    movie.once(movie.twin(path), stamp(path), True)
    samples = json.loads(path.read_bytes())
    if (
        samples["plan"] != PIN
        or samples["groups"].keys() != SOURCES.keys()
        or pins.keys() != SOURCES.keys()
    ):
        raise ValueError("Invalid capture")
    studies = {}
    film = {}
    sources = dict(spec["sources"])
    for kind, worker in SOURCES.items():
        if worker.OUT.is_symlink() or worker.RAW.is_symlink() or digest(worker.OUT) != pins[kind]:
            raise ValueError("Wrong official motion report")
        x = inputs(kind, spec, False)
        rows = worker.store.read(worker.RAW, worker.store.LIMIT)
        verified = worker.evaluate(x, rows)
        if encode(dict(**verified, archive=digest(worker.RAW))) != worker.OUT.read_bytes():
            raise ValueError("Failed to recover published motion")
        sources[str(worker.OUT)] = pins[kind]
        sources[str(worker.RAW)] = digest(worker.RAW)
        matrix = movie.motion_trials.matrix(x.record["drawings"], x.settings, rows)
        film.update(movie.join(samples["groups"][kind], rows, matrix))
        studies[kind] = x
    gallery = geometry(spec, studies)
    if set(film) != set(gallery["designs"]):
        raise ValueError("Drawing and trajectory mismatch")
    drawing_sha = movie.sha(encode(gallery))
    motion = dict(
        version=spec["version"],
        plan=PIN,
        geometry=drawing_sha,
        trim=pins[trims.NAME],
        exchange=pins[edit.NAME],
        columns=movie.config()["columns"],
        designs=film,
    )
    data = dict(**gallery, motion=motion, sources=sources)
    raw = PREFIX + encode(data).strip() + b";\n"
    if b"<" in raw or len(raw) > 2800000:
        raise ValueError("Unexpected page contents")
    note = dict(
        plan=PIN,
        script=digest(Path(__file__)),
        raw=digest(path),
        studies=pins,
        geometry=drawing_sha,
        drawings=len(film),
        runs=sum(len(p["trials"]) for p in film.values()),
        samples=sum(len(v["samples"]) for p in film.values() for v in p["trials"].values()),
        bytes=len(raw),
        sha256=movie.sha(raw),
    )
    return raw, encode(note)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("validate", "record", "repeat", "publish", "verify"))
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--trim")
    cli.add_argument("--exchange")
    opt = cli.parse_args()
    path = opt.capture
    if opt.mode == "validate":
        spec = config()
        data = geometry(spec, {k: inputs(k, spec, False) for k in SOURCES})
        print(len(data["designs"]), data["base"], movie.sha(encode(data)))
        return
    if not path or path.is_symlink():
        cli.error("Specify a private sample file")
    if opt.mode in ("record", "repeat"):
        if opt.trim or opt.exchange:
            cli.error("No motion results before capture")
        movie.once(path, capture(), opt.mode == "repeat")
        if opt.mode == "repeat":
            twin = movie.twin(path)
            movie.once(twin, stamp(path), twin.exists())
        print(digest(path))
        return
    raw, note = finish(path, {trims.NAME: opt.trim, edit.NAME: opt.exchange})
    movie.once(OUTPUT, raw, opt.mode == "verify")
    movie.once(RECEIPT, note, opt.mode == "verify")
    print(digest(RECEIPT))


if __name__ == "__main__":
    main()
