"""Identify unseen starting geometries through the Two Cuts and Opposite Teeth protocols."""

from __future__ import annotations

from atompile import eight_moves as study
from atompile import opposite_teeth as previous
from atompile.fetch import digest

from . import brake_trials as history
from . import opposite_teeth as earlier

d = study.d


def exclusions():
    sources = study.settings()["sources"]
    cfg = previous.settings()
    old, first, _ = earlier.references(cfg)
    past, blocked = history.history(old["earlier"])
    chosen = d.read(previous.PLAN, sources[str(previous.PLAN)])
    if d.encode(previous.choose(cfg, old, past, blocked, first)) != d.encode(chosen):
        raise ValueError("Historical drawings changed")
    used = set(past)
    for split in d.PANELS:
        used.update(study.cycle(w) for w in d.names(old["drafts"][split], split))
    used.update(study.cycle(w) for w in first["names"])
    if d.stamp(sorted(used)) != chosen["excluded"]:
        raise ValueError("Past rotation inventory changed")
    used.update(study.cycle(w) for q in chosen["drafts"] for w in d.choices(q))
    if (
        len(used) != chosen["exclusions"] + chosen["inventory"]["rotations"]
        or d.stamp(sorted(blocked)) != old["balance"]
    ):
        raise ValueError("Wrong prior wheel or balance inventory")
    return used, blocked


def prepare(verify, reserve):
    path = study.PLAN
    if path.is_symlink() or path.exists() != verify:
        raise ValueError("Create a fresh plan or verify an existing one")
    past, blocked = exclusions()
    out = study.draw(past, blocked)
    if not verify:
        history.search.m.f.budget(path.parent, reserve, d.LIMIT)
    history.search.src.write_once(path, d.encode(out), verify)
    sha = digest(path)
    if study.locked(sha) != [v["initial"] for v in out["drawings"]]:
        raise ValueError("Different saved wheel plans")
    print(path, sha, out["history"], out["blocked"], out["rejected"], out["inventory"], flush=True)
