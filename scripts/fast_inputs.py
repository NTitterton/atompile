"""Match all estimated settings with the direct schedule using only the printed requests."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import fast_tables as tables
import numpy as np
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import fast_estimates as fe
from nanollm.gears.tournament import fingerprint

menu = store.menu
panel = menu.panel
NAME = "fast-inputs.json"


def recover(locations, cfg, scheduled):
    """Reproduce the direct simulator's first-seen index and its entire ordered setup list."""
    flat = locations.ravel()
    _, first, back = np.unique(flat, return_index=True, return_inverse=True)
    seq = first.argsort()
    positions = flat[first[seq]]
    links = np.argsort(seq)[back].astype("<i4")
    address = hashlib.sha256(links.tobytes()).hexdigest()
    if len(positions) != scheduled["motions"] or address != scheduled["links"]:
        raise ValueError("Estimate indices do not reproduce the registered schedule")
    out = []
    for i, x, y, k, j, z in np.stack(np.unravel_index(positions, fe.SHAPE), axis=-1).tolist():
        mode = (*fe.NOMINAL, -1, -2, -3)[z]
        cmd = menu.setup(fe.cf.PAIRS[i], x + 1, y + 1, k, fe.LOADS[j], mode, cfg)
        out.append(cmd.token)
    if len(set(out)) != len(out) or fingerprint(out) != scheduled["settings"]:
        raise ValueError("Different direct operating conditions")
    return positions, address


def as_inputs(rows, grid):
    """No response labels. Check that the numeric features preserve approximate credit."""
    chunks = []
    choices = []
    counts = np.zeros(4, dtype=int)
    for j in range(0, len(rows), 192):
        block = rows[j : j + 192]
        questions = [fe.encoding.parse(r["prompt"]) for r in block]
        if [q.mesh for q in questions] != [q["mesh"] for q in block]:
            raise ValueError("Changed pair")
        chunks.append(fe.indices(questions))
        raw, limits = grid.lookup(questions)
        ok, y = grid.predict(questions)
        counts += ok.sum((0, 1))
        chosen = grid.choose(questions)
        choices.extend(fe.ta.CODES[j] for j in chosen)
        v = grid.inputs(questions).reshape(*y.shape, len(fe.MEASURES))
        if (
            not np.array_equal(v[..., -2], ok)
            or not np.array_equal(v[..., -1], y.astype(np.float32))
            or not np.array_equal(fe.passed(raw, limits), ok)
            or not np.array_equal(chosen, y.mean(-1).round(10).argmax(-1))
        ):
            raise ValueError("Inconsistent estimated grades")
    idx = np.concatenate(chunks)
    return idx, choices, counts.tolist()


def run(a):
    grid = tables.read()
    schedule = panel.read(a.reports / "full-menu.json")
    states = panel.read(a.reports / "full-states.json")
    spec = tables.settings()
    if digest(a.reports / "full-menu.json") != spec["schedule"] or states["protocol"] != digest(
        store.POLICY
    ):
        raise ValueError("Wrong schedule")
    report = dict(
        configuration=tables.PIN,
        table=digest(tables.DEST),
        estimates=digest(tables.RECEIPT),
        states=digest(a.reports / "full-states.json"),
        script=digest(Path(__file__)),
        roles={},
        splits={},
        interpolated={},
    )
    seen = set()
    _, cfg = menu.settings()
    for split, roles in menu.ROLES.items():
        direct = schedule["splits"][split]
        all_locations = []
        for role in roles:
            t = states["roles"][role]["prompts"]
            prompts = store.load(a.cache, role, "prompts", t).to_pylist()
            ids = [r["id"] for r in prompts]
            locations, picks, passes = as_inputs(prompts, grid)
            ref = direct["roles"][role]
            if (
                fingerprint(ids) != ref["order"]
                or len(set(ids)) != ref["requests"]
                or locations.size != ref["grades"]
                or len(np.unique(locations)) != ref["motions"]
            ):
                raise ValueError("Different direct task")
            all_locations.append(locations)
            report["roles"][role] = dict(
                **ref,
                indices=fe.ta.array_key(locations.astype("<i4")),
                estimated_passes=passes,
                choices=fingerprint(picks),
                different_codes=len(set(picks)),
            )
            report["interpolated"][role] = dict(zip(ids, picks, strict=True))
        values, key = recover(np.concatenate(all_locations), cfg, direct)
        if seen.intersection(values.tolist()):
            raise ValueError("Duplicate settings across splits")
        seen.update(values.tolist())
        report["splits"][split] = dict(n=len(values), settings=direct["settings"], links=key)
        print(split, len(values), key, flush=True)
    report.update(motions=len(seen), grades=sum(d["grades"] for d in report["roles"].values()))
    if report["motions"] != 147072 or report["grades"] != 3283200:
        raise ValueError("Incomplete direct schedule")
    target = a.dest or a.reports / NAME
    panel.source.write_once(target, report)
    print(report["motions"], report["grades"], digest(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=menu.REPORTS)
    p.add_argument("--dest", type=Path)
    run(p.parse_args())
