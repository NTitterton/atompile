"""Return the 120B designer to the original machines every two training rounds."""

from __future__ import annotations

import json
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league

from . import cache, contest, study, supervised

PIN = "17cb0e39bb3cc6b48891fd6daebdb73acc2831eae560cbb7c85bc803c3db24fb"
CONFIG = game.ROOT / "configs/repair-reset.json"
ROOT = Path("runs/repair-reset")
RECORD = Path("reports/repair-reset-league.json")


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Unexpected reset protocol")
    spec = json.loads(CONFIG.read_bytes())
    run = spec["training"]
    base = contest.cfg()
    if (
        spec["study"] != study.PIN
        or run["rounds"] != base["rounds"]
        or run["lanes"] != base["lanes"]
        or run["shared"] != run["return_after"]
        or run["rounds"] % run["return_after"]
        or run["budget"] != base["rounds"] * base["lanes"] * (base["children"] + 1) * 4
        or run["new_launches"] * run["rounds"] != run["budget"] * (run["rounds"] - run["shared"])
    ):
        raise ValueError("Different training condition or launch budget")
    return spec


def original():
    for name, sha in settings()["inputs"].items():
        if digest(game.ROOT / "reports" / (name + ".json")) != sha:
            raise ValueError("The reference study changed")
    return json.loads((game.ROOT / "reports/repair-league.json").read_bytes())


def first_builds():
    starts = game.openings()
    return starts * (settings()["training"]["lanes"] // len(starts))


def starting(step, prior):
    """Reset machines only. Optimizer states, opponent and RNG schedule continue."""
    cfg = settings()["training"]
    if step not in range(cfg["rounds"]) or len(prior) != cfg["lanes"]:
        raise ValueError("Invalid step or lane count")
    return first_builds() if step % cfg["return_after"] == 0 else prior


def recipe(reference):
    n = settings()["training"]["shared"]
    return dict(
        protocol=PIN,
        reference=reference["recipe"],
        previous=reference["rounds"][n - 1]["seal"],
        source=digest(Path(__file__)),
    )


def previous(step, chain, branch):
    if step != settings()["training"]["shared"]:
        return chain
    if chain != branch["previous"]:
        raise ValueError("Expected the two unchanged original rounds")
    return fingerprint(dict(initial=chain, fork=branch))


def initialize(source, folder, record, anchor):
    """Give the original checkpoints a read-only role. Do not link optimizers across runs."""
    if folder.resolve() == source.resolve():
        raise ValueError("Use an independent directory for the reset experiment")
    if digest(source / "origin.json") != record["recipe"]:
        raise ValueError("Expected the original 120B run")
    league.ensure(folder / "origin.json", contest.recipe(anchor), verify=False)
    if digest(folder / "origin.json") != record["recipe"]:
        raise ValueError("Run on the same host with the same frozen training code")
    for step in range(settings()["training"]["shared"]):
        unit = f"round-{step:03}"
        if not (folder / unit).exists():
            cache_path = source / unit
            if digest(cache_path / "commit.json") != record["rounds"][step]["seal"]:
                raise ValueError("Unexpected starting checkpoint")
            with TemporaryDirectory(dir=folder) as stage:
                target = Path(stage) / unit
                target.mkdir()
                for name in ("commit.json", *contest.FILES):
                    shutil.copyfile(cache_path / name, target / name)
                target.rename(folder / unit)
    league.ensure(folder / "branch.json", recipe(record), verify=False)


def check_start(folder, reference):
    if digest(folder / "origin.json") != reference["recipe"]:
        raise ValueError("Unexpected original training identity")
    initial = json.loads((folder / "origin.json").read_bytes())
    league.consistent(initial["game"])
    if initial["run"] != study.PIN or initial["procedure"] != digest(Path(contest.__file__)):
        raise ValueError("Unexpected training procedure")
    branch = recipe(reference)
    league.ensure(folder / "branch.json", branch, verify=True)
    return branch


def summary(seals, branch, final, adapter):
    cfg = settings()["training"]
    n = sum(v["outcomes"][k]["launches"] for v in seals for k in ("parent", "repairs"))
    if n != cfg["budget"] or [v["index"] for v in seals] != list(range(cfg["rounds"])):
        raise ValueError("Incomplete reset training")
    return dict(
        branch=branch,
        rounds=seals,
        launches=n,
        new_launches=cfg["new_launches"],
        final=[b.program for b in final],
        adapter=adapter,
        protocol=PIN,
    )


def run(
    training,
    folder,
    *,
    pool=None,
    net=None,
    codec=None,
    check=None,
    reserve=10,
    limit=None,
    recompute=False,
    prepare=False,
):
    """Fork the verified two-round prefix, optionally replaying all designer gradients."""
    cfg = settings()["training"]
    count = cfg["rounds"] if limit is None else limit
    if not cfg["shared"] <= count <= cfg["rounds"]:
        raise ValueError("Resume only from the complete two-round prefix")
    verify = pool is None and not prepare
    if prepare and (count != cfg["shared"] or recompute or pool is not None):
        raise ValueError("Preparation copies only the shared rounds")
    if (pool is not None or recompute) and (net is None or codec is None or check is None):
        raise ValueError("Expected a live 120B checkpoint")
    if recompute and not verify:
        raise ValueError("Gradient replay is read-only")

    reference = original()
    if digest(training / "supervised/supervised.json") != settings()["inputs"]["repair-supervised"]:
        raise ValueError("Unexpected supervised run")
    anchor = supervised.chosen(training / "supervised")
    if not verify:
        cache.budget(folder, reserve, 160_000_000)
        initialize(training / "league", folder, reference, anchor)
    branch = check_start(folder, reference)
    initial = json.loads((folder / "origin.json").read_bytes())
    expected = contest.recipe(anchor)
    if verify:
        expected["game"] = initial["game"]
    if initial != expected:
        raise ValueError("Changed initial adapter or original procedure")

    tester, optimizer, builds = contest.begin()
    chain = reference["recipe"]
    notes = []
    for step in range(count):
        shared = step < cfg["shared"]
        if not verify and not shared:
            cache.budget(folder, reserve, 220_000_000)
        builds, chain, seal = contest.fit_step(
            folder,
            step,
            previous(step, chain, branch),
            anchor,
            starting(step, builds),
            tester,
            optimizer,
            None if shared else pool,
            net=net,
            codec=codec,
            check=check,
            recompute=recompute,
        )
        if shared and chain != reference["rounds"][step]["seal"]:
            raise ValueError("Shared training diverged before the intervention")
        note = dict(
            index=step,
            seal=chain,
            designer=seal["designer"],
            tester=seal["round"]["tester"],
            outcomes=seal["round"]["results"],
        )
        notes.append(note)
        print(
            "Round",
            step + 1,
            "changes",
            note["outcomes"]["changed"],
            "promotions",
            note["outcomes"]["promoted"],
            chain,
            flush=True,
        )
    if count < cfg["rounds"]:
        return None
    final = folder / f"round-{count - 1:03}" / "adapter.safetensors"
    report = summary(notes, branch, builds, digest(final))
    league.ensure(folder / "league.json", report, verify=verify)
    return report


def trajectory(folder, report):
    """Portable replay uses the public JSON receipts only, no hidden vectors."""
    from . import experience

    reference = original()
    branch = check_start(folder, reference)
    chain = reference["recipe"]
    tester, opt, builds = contest.begin()
    notes = []
    for step in range(settings()["training"]["rounds"]):
        builds, chain, note, adapter, context = experience.replay(
            folder, step, previous(step, chain, branch), starting(step, builds), tester, opt
        )
        if step < settings()["training"]["shared"] and chain != reference["rounds"][step]["seal"]:
            raise ValueError("Unexpected starting trajectory")
        notes.append(note)
        yield step, experience.tables(context)
    compare_lock(report, summary(notes, branch, builds, adapter))
