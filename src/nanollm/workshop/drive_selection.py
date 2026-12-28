"""Build leakage-separated choices for the two-drive GPT-OSS ranking comparison."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from atompile import drive_choices as choices
from atompile.fetch import atomic_json, digest
from nanollm.rival import game

from . import two_drives as study

CONFIG = game.ROOT / "configs/drive-selector.json"
PIN = "40a29fe3805fed785b5bad3025714fe82d9682efc4063a9e776c6deab42db75d"
ROOT = Path("runs/drive-selector")
TRAIN = Path("reports/drive-selector-fit.json")
SEAL = Path("reports/drive-selector-choices.json")
REPORT = Path("reports/drive-selector.json")
POLICIES = ("base", "supervised", "direct", "league")
WORDS = ("Yes", "No")


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed selector study")
    cfg = json.loads(CONFIG.read_bytes())
    model = json.loads((game.ROOT / "configs/models.json").read_bytes())["gpt-oss"]
    if (
        cfg["revision"] != model["revision"]
        or cfg["backbone"] != model["model"]
        or cfg["study"] != study.PIN
        or cfg["test"]["roles"] != study.settings()["selection"]["groups"]
        or tuple(cfg["test"]["panels"]) != study.PANELS
        or game.PIN != choices.RIVALS
    ):
        raise ValueError("Changed machine, backbone or panel definition")
    return cfg


def identity(value):
    return hashlib.sha256(choices.compact(value).encode()).hexdigest()


def prompt(code, sites):
    """A single machine. No prior decision, menu order or measured result enters the query."""
    b = json.loads(code)
    if set(b) != set(choices.FIELDS):
        raise ValueError("Expected a two-drive machine")
    lines = [
        "Rigid S8 driver, H16 follower. Remove these carbon rows per tooth, then cap with H.",
    ]
    for side in ("S8", "H16"):
        mask = b[side.lower() + "_mask"]
        cuts = [k for j, k in enumerate(choices.CUTS) if mask & (1 << j)]
        lines.append(f"{side} removed rows " + (" ".join(cuts) or "none"))
    lines.extend(
        [
            f"Shaft spacing {b['span']:.6f} Å, axial offset {b['axial']:.6f} Å, register {b['clock']} teeth.",
            "Installations by start tooth, spacing and axial errors (Å), pitch period (ps), load (pN nm), contact scale.",
        ]
    )
    for s in sites:
        start, dx, dz, period, load, scale = choices.condition(
            asdict(game.Installation(*s)), game.settings()
        )
        lines.append(f"{start} {dx:.5f} {dz:.5f} {period:.4f} {load:.3f} {scale:.6f}")
    lines.extend(
        [
            "Run 16 pitches forward and backward from rest and in motion, at prescribed speed and at steady half-load torque. Keep engagement, reaction at most 8 nN and clearance at least 0.68 contact diameters. Under torque track speed too.",
            "Pick a listed installation uniformly. With equal odds require all eight starts or one uniformly random start to pass. Would this machine succeed? Answer Yes or No.",
        ]
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class Menu:
    id: str
    codes: tuple[str, ...]
    sites: tuple[tuple, ...]
    units: tuple[tuple[int, ...], ...] | None

    def __post_init__(self):
        if (
            not self.id
            or self.codes != tuple(choices.ordered(set(self.codes)))
            or not 2 <= len(self.codes) <= 6
            or len(self.sites) not in (4, 8)
            or len(set(self.sites)) != len(self.sites)
        ):
            raise ValueError("Invalid selector menu")
        for s in self.sites:
            game.Installation(*s)
        if self.units is not None and (
            len(self.units) != len(self.codes)
            or any(
                len(r) != len(self.sites)
                or any(type(n) is not int or n not in (*range(8), 16) for n in r)
                for r in self.units
            )
        ):
            raise ValueError("Invalid training outcomes")

    @property
    def questions(self):
        return [prompt(code, self.sites) for code in self.codes]


def recovered(db, cfg):
    search = study.settings()["search"]
    expected = {
        stage: tuple(tuple(s.vector) for s in game.draw(search["seed"], i, count=n))
        for i, (stage, n) in enumerate(search["stages"].items())
        if stage in choices.CASES
    }
    menus = []
    decisions = set()
    for _, row in choices.examples(db, cfg):
        codes = tuple(choices.ordered(row["starts"]))
        sites = tuple(tuple(game.Installation(**v).vector) for v in row["installations"].values())
        units = tuple(tuple(a[2] for a in row["starts"][c]) for c in codes)
        if sites != expected[row["stage"]]:
            raise ValueError("Unexpected installations in selector training")
        if decisions.intersection(row["decisions"]):
            raise ValueError("Repeated training decision")
        decisions.update(row["decisions"])
        menus.append(Menu(row["id"], codes, sites, units))
    if len(decisions) != 382 or len({m.id for m in menus}) != len(menus):
        raise ValueError("Unexpected training menus")
    # Cache equally sized installation lists together to limit padding in host memory.
    return sorted(menus, key=lambda m: (len(m.sites), m.id))


def from_receipts(root=study.ROOT):
    """Use the existing verified search and read only stages ending with round3."""
    from . import two_archive

    class Train(two_archive.Tables):
        def add(self, name, row):
            if name in ("members", "panels"):
                super().add(name, row)

    class Read:
        def batches(self, name, split):
            if name not in ("members", "panels") or split != "train":
                raise ValueError("Only the training members and panels are allowed")
            yield from saved.table(name, split).to_batches()

    saved = Train()
    study.search(root, through="round3", emit=saved)
    return recovered(Read(), game.settings())


def from_archive(source, sha256=None):
    db, cfg, _ = choices.training(source, sha256)
    return recovered(db, cfg)


def build_code(design):
    return choices.compact(dict(zip(choices.FIELDS, design.vector, strict=True)))


def deployment(sha):
    """Use the identities of the finalists and fresh inputs only. No panel files are opened."""
    cfg = settings()["test"]
    groups = study.locked(sha)
    table = json.loads(study.SEAL.read_bytes())["stages"]["validation"]["rankings"]
    lookup = {k: build_code(groups[k][0].design) for k in cfg["roles"]}
    scores = {}
    for role in lookup:
        top = max(table[role], key=lambda r: (r["score"], r["work_tiebreak"]))
        scores[role] = [top["score"], top["work_tiebreak"]]
    fixed = max(lookup, key=scores.__getitem__)
    codes = tuple(choices.ordered(set(lookup.values())))
    sites = study.installations()["test"]
    n = cfg["installations_per_request"]
    if len(sites) != n * cfg["requests"]:
        raise ValueError("Changed installation count")
    requests = [
        Menu(f"request.{i // n:03}", codes, tuple(tuple(s.vector) for s in sites[i : i + n]), None)
        for i in range(0, len(sites), n)
    ]
    return requests, dict(selection=sha, machines=lookup, validation=scores, fixed=fixed)


def book(menus, *, deployment=None):
    phase = "fit" if deployment is None else "predict"
    if not menus or any((m.units is None) != (phase == "predict") for m in menus):
        raise ValueError("Labels must be confined to fit")
    return dict(protocol=PIN, phase=phase, deployment=deployment, menus=[asdict(m) for m in menus])


def materialize(root, menus, *, deployment=None, verify=False):
    doc = book(menus, deployment=deployment)
    path = root / (doc["phase"] + "-menus.json")
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, doc)
    # Compare canonical JSON values after the tuple-to-list conversion.
    if json.loads(path.read_bytes()) != json.loads(choices.compact(doc)):
        raise ValueError("Existing selector menus do not match")
    print(
        f"{doc['phase']} {len(menus)} menus, {sum(len(m.codes) for m in menus)} options",
        digest(path),
    )


def restore(root, phase):
    if phase not in ("fit", "predict"):
        raise ValueError("Unknown selector stage")
    path = root / (phase + "-menus.json")
    doc = json.loads(path.read_bytes())
    menus = [
        Menu(
            m["id"],
            tuple(m["codes"]),
            tuple(map(tuple, m["sites"])),
            None if m["units"] is None else tuple(map(tuple, m["units"])),
        )
        for m in doc["menus"]
    ]
    if (
        doc != json.loads(choices.compact(book(menus, deployment=doc["deployment"])))
        or doc["phase"] != phase
    ):
        raise ValueError("Different selector input")
    return menus, digest(path)
