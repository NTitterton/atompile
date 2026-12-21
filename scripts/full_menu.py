"""Map every v1 mounting and load to a reusable full-cycle physical setting."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cycle_panel as panel
import cycle_trials as tables
import numpy as np
import robust_turns as rt

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint as prompt_id
from nanollm.gears import transfer
from nanollm.gears.surface import AXIAL, CLOCKS, LOW
from nanollm.gears.tournament import fingerprint

CONFIG = panel.BASE / "configs/full-turns.json"
REPORTS = panel.BASE / "reports"
MACHINES = Path("artifacts/snapshots/v1/machines")
MENU = transfer.GEAR_ACTIONS
SPLITS = ("train", "validation", "test")
ROLES = {"train": ["train", "play"], "validation": ["validation"], "test": ["test"]}


def settings():
    spec = panel.read(CONFIG)
    cfg = panel.read(rt.CFG)
    parallel = panel.read(panel.source.TRANSFER)
    if (
        digest(rt.CFG) != spec["protocol"]
        or digest(panel.source.TRANSFER) != spec["transfer"]
        or spec["groups"] != {k: list(v) for k, v in rt.GEARS.items()}
        or spec["roles"] != ROLES
        or spec["machines"] != cfg["machines"]
        or spec["cad"] != panel.CAD
        or spec["actions"] != len(MENU)
        or spec["cases"] != list(tables.CASES)
        or spec["cases"] != list(cfg["cases"])
        or cfg["cases"] != parallel["cases"]
        or spec["step_ps"] != cfg["dt_ps"][0]
        or spec["step_ps"] != parallel["dt_ps"]
    ):
        raise ValueError("Different geometry or physical protocol")
    return spec, cfg


def partition(records, spec, folder=REPORTS):
    """Reconcile the four existing panels before marking the remaining requests."""
    test = spec["test"]
    first, second, third, fourth = (
        panel.OLD,
        folder / panel.PANEL.name,
        folder / "cycle-evaluation.json",
        folder / "shortlist.json",
    )
    for path, key in zip(
        [first, second, third, fourth], ["first", "second", "third", "fourth"], strict=True
    ):
        if digest(path) != test[key]:
            raise ValueError("Changed earlier benchmark")
    content = tables.read(folder / tables.DECISIONS, panel.read(third)["files"][tables.DECISIONS])
    seen = [
        set(panel.read(first)["proposals"]),
        {r["id"] for r in panel.read(second)["panel"]},
        {r["id"] for r in tables.rows(content)},
        {r["id"] for r in panel.read(fourth)["requests"]},
    ]
    n = test["cells"]
    prefix = {r.id: i for i, r in transfer.select(records, test["skip"])}
    cells = {}
    for q in records:
        b = rt.MovingBrief(**json.loads(q.details))
        cells.setdefault((b.mesh, b.load, b.pitch), []).append(q.id)
    positions = {}

    def order(k):
        return hashlib.sha256((transfer.VERSION + "\0" + k).encode()).digest()

    for values in cells.values():
        positions.update({k: i for i, k in enumerate(sorted(values, key=order))})
    if (
        len(cells) != n
        or min(map(len, cells.values())) <= test["skip"]
        or {k: v for k, v in positions.items() if v < test["skip"]} != prefix
    ):
        raise ValueError("Different test ordering")
    start = 0
    for previous, count in zip(seen, test["panels"], strict=True):
        stop = start + count // n
        if (
            len(previous) != count
            or {k for k, i in positions.items() if start <= i < stop} != previous
        ):
            raise ValueError("Different panel or overlap")
        start = stop
    if (
        len(positions) != len(records)
        or start != test["skip"]
        or sum(i >= start for i in positions.values()) != test["remaining"]
    ):
        raise ValueError("Wrong final cohort")
    return positions


def geometry(mesh):
    first, last = (int(a[1:]) for a in mesh.split("-"))
    return SimpleNamespace(
        key=mesh, driver=SimpleNamespace(teeth=first), follower=SimpleNamespace(teeth=last)
    )


def setup(mesh, x, y, k, load, mode, cfg):
    """Positive mode is a nominal period. Negative modes index perturbed cases."""
    case = tables.CASES[0 if mode > 0 else -mode]
    c = cfg["cases"][case]
    pitch = mode if mode > 0 else c["pitch_ps"]
    span = round(float(LOW[mesh]) + x * (0.15 if mesh == "P6-P6" else 0.25), 4)
    length = math.lcm(*(int(a[1:]) for a in mesh.split("-")))
    return rt.Setup(
        mesh,
        span + c.get("span_delta", 0.0),
        float(AXIAL[y]) + c.get("axial_delta", 0.0),
        int(CLOCKS[k]),
        float(pitch),
        float(load * c.get("load_multiplier", 1.0)),
        c.get("cold", False),
        c.get("scale", 1.0),
        length,
        cfg["dt_ps"][0],
    )


def assignment(briefs, cfg):
    """One integer address per question, action and condition. Never key a motion by support."""
    positions = {}
    links = np.empty((len(briefs), len(MENU), len(tables.CASES)), dtype=np.int32)
    moves = []
    representatives = []
    for i, b in enumerate(briefs):
        for j, (x, y, k) in enumerate(b.points.tolist()):
            group = b.mesh, x, y, k, b.load
            for case_idx, mode in enumerate((b.pitch, -1, -2, -3)):
                address = (*group, mode)
                idx = positions.setdefault(address, len(positions))
                if idx == len(moves):
                    moves.append(setup(*address, cfg))
                    representatives.append(i)
                links[i, j, case_idx] = idx
    return tuple(moves), tuple(representatives), links


@dataclass(frozen=True)
class Menu:
    split: str
    records: tuple
    roles: tuple[str, ...]
    positions: dict[str, int]
    briefs: tuple[rt.MovingBrief, ...]
    moves: tuple[rt.Setup, ...]
    representatives: tuple[int, ...]
    links: np.ndarray
    tokens: tuple[str, ...]

    def brief(self, i):
        return self.briefs[self.representatives[i]]

    def summary(self):
        roles = {}
        for role in ROLES[self.split]:
            idx = [i for i, r in enumerate(self.roles) if role == r]
            subset = self.links[idx]
            roles[role] = dict(
                requests=len(idx),
                placements=len(idx) * len(MENU),
                grades=subset.size,
                motions=len(np.unique(subset)),
                order=fingerprint([self.records[i].id for i in idx]),
            )
        key = self.positions
        skip = panel.read(CONFIG)["test"]["skip"]
        cells = Counter(
            (b.mesh, b.load, b.pitch)
            for b, r in zip(self.briefs, self.records, strict=True)
            if key and key[r.id] >= skip
        )
        return dict(
            roles=roles,
            motions=len(self.moves),
            meshes=dict(Counter(k.mesh for k in self.moves)),
            settings=fingerprint(self.tokens),
            links=hashlib.sha256(self.links.astype("<i4", copy=False).tobytes()).hexdigest(),
            final=fingerprint(sorted(k for k, v in key.items() if v >= skip)) if key else None,
            counts=[[*k, v] for k, v in sorted(cells.items())],
        )


def load(root, split):
    spec, cfg = settings()
    archive = Snapshot(root, sha256=spec["machines"])
    records = []
    roles = []
    briefs = []
    for role in ROLES[split]:
        path = referenced(archive.root, archive.files, f"data/design/{role}/drive.parquet")
        for r in examples([path]):
            b = rt.MovingBrief(**json.loads(r.details))
            if (
                r.task != "drive"
                or r.split != split
                or r.group != "mesh/" + b.mesh
                or r.object != b.mesh
                or r.id != prompt_id(r.prompt)
                or b.mesh not in rt.GEARS[split]
                or tuple(r.actions) != MENU
            ):
                raise ValueError("Changed placement request")
            records.append(r)
            roles.append(role)
            briefs.append(b)
    if len({q.id for q in records}) != len(records) or Counter(roles) != {
        r: spec["requests"][r] for r in ROLES[split]
    }:
        raise ValueError("Changed cohort")
    slots = partition(records, spec) if split == "test" else {}
    moves, reps, links = assignment(briefs, cfg)
    tokens = tuple(s.token for s in moves)
    if len(moves) != spec["motions"][split] or len(set(tokens)) != len(moves):
        raise ValueError("Wrong number of unique settings")
    return Menu(
        split, tuple(records), tuple(roles), slots, tuple(briefs), moves, reps, links, tokens
    )


def check(source, data):
    """Confirm all nominal addresses on the supplied CAD and all four conditions per move."""
    spec, cfg = settings()
    ref = referenced(source.root, source.files, rt.REFERENCE)
    if digest(ref) != spec["cad"]:
        raise ValueError("Different rotor geometry")
    grids = {m: rt.Grid(rt.Mesh.parse(m, ref), 0) for m in rt.GEARS[data.split]}
    for i, k in enumerate(data.moves):
        if data.brief(i).mesh != k.mesh:
            raise ValueError("Different mesh")
    seen = set()
    spans = {m: g.span for m, g in grids.items()}
    for b, addresses in zip(data.briefs, data.links, strict=True):
        for (x, y, z), indices in zip(b.points.tolist(), addresses.tolist(), strict=True):
            for case, i in zip(tables.CASES, indices, strict=True):
                motion = data.moves[i]
                mesh = grids[b.mesh].mesh
                c = cfg["cases"][case]
                # Pitch matters only when the protocol has no prescribed override.
                if (
                    motion.mesh != b.mesh
                    or motion.span != float(spans[b.mesh][x]) + c.get("span_delta", 0)
                    or motion.axial != float(AXIAL[y]) + c.get("axial_delta", 0)
                    or motion.clock != CLOCKS[z]
                    or motion.load != b.load * c.get("load_multiplier", 1.0)
                    or motion.pitch != c.get("pitch_ps", b.pitch)
                    or motion.pitches != math.lcm(mesh.driver.teeth, mesh.follower.teeth)
                    or motion.scale != c.get("scale", 1.0)
                    or motion.cold != c.get("cold", False)
                    or motion.dt != spec["step_ps"]
                ):
                    raise ValueError("Wrong motion address")
                seen.add(i)
    if len(seen) != len(data.moves):
        raise ValueError("Unused motion")
    return {m: g.mesh for m, g in grids.items()}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=MACHINES)
    p.add_argument("--out", type=Path, default=REPORTS / "full-menu.json")
    args = p.parse_args()
    spec, _ = settings()
    source = Snapshot(args.machines, sha256=spec["machines"])
    report = dict(
        protocol=digest(CONFIG), machines=source.sha256, action_order=list(MENU), splits={}
    )
    for split in SPLITS:
        data = load(args.machines, split)
        check(source, data)
        report["splits"][split] = data.summary()
        print(split, len(data.moves), data.links.shape, flush=True)
    panel.source.write_once(args.out, report)
    print("menu", digest(args.out))
