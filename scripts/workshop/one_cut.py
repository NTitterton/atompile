"""Run or replay the fixed-059 baseline with and without an acceptance test."""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import integrity
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.rival import evaluation, game, league, repair
from nanollm.workshop import assess, dataset, episode_archive, evidence, reset_test
from nanollm.workshop import one_cut as cut


def published(tmp, folder, pin, *, episodes=False):
    """Read only test receipts, with all paths supplied by the frozen protocols."""
    integrity.verify(folder, sha256=pin)
    db = Snapshot(folder, sha256=pin)
    table = episode_archive.read(db, "receipts", "test")
    if episodes:
        roots = {"evaluation": tmp / "reset"}
        inventory = episode_archive.inventory("test")
    else:
        roots = {"evaluation": tmp / "learned", "controls": tmp / "controls"}
        inventory = (r for r in evidence.addresses() if r[0] != "fit")
    evidence.restore(table, roots, inventory)
    return roots


def differences(book, rows, doc, learned, *, reset=None, reset_sha=None):
    """Explain disagreements without changing the decisions or the paired comparison."""
    cfg, _, first = cut.inputs()
    ids = range(doc["first"], doc["stop"])
    if reset is None:
        origin = first
        root, pin = learned, cfg["repair-training-selection"]
        observed, batches = assess.select(root, origin["models"])
        names = {k: k for k in ("sft", "league")}
    else:
        origin = reset_test.locked(reset_test.SEAL, reset_sha)
        root, pin = reset, reset_sha
        observed, batches = reset_test.selection(root, origin["models"])
        names = reset_test.SLOTS
    if origin != observed:
        raise ValueError("Changed repair sessions")
    details = {name: [] for name in names.values()}
    counters = {k: dict(eligible=0, offered=0, helpful=0, offered_helpful=0) for k in details}
    cases = (v for batch in batches for v in batch["records"])
    for i, session, mapping in zip(ids, cases, origin["builds"], strict=True):
        rule = book["builds"][i]
        if i != session["index"] or rule["opening"] != session["opening"]:
            raise ValueError("Different initial machines")
        deployed = mapping if reset is None else reset_test.slots(mapping)
        for slot, name in names.items():
            answer = session["arms"][slot]
            moves = answer["turns"]
            offered = any(m["build"] == rule["fixed"] for m in moves)
            adopted = rule["conditional"] != rule["opening"]
            if rule["fixed"] != rule["opening"]:
                count = counters[name]
                count["eligible"] += 1
                count["offered"] += offered
                count["helpful"] += adopted
                count["offered_helpful"] += offered and adopted
            if answer["build"] == rule["conditional"]:
                continue
            entry = dict(
                index=i,
                codes=[m["code"] for m in moves],
                actual=[m["diagnosis"] for m in moves],
                choice=answer["choice"],
                selected=answer["build"],
                offered=offered,
                rule=rule["conditional"],
                original=rule["opening"],
                coarse_model=answer["scores"][answer["choice"]],
                coarse_rule=max(rule["grades"]),
            )
            for label in doc["panels"]:
                _, start, changed = rows[i, label]
                trial = assess.panel(root, pin, i, label, deployed)["results"][slot]
                entry[label] = dict(
                    model=game.grade(trial), rule=game.grade(changed if adopted else start)
                )
            details[name].append(entry)
    for name, changes in details.items():
        if len(changes) + doc["agree"][name] != len(ids):
            raise ValueError("Missed a deployment difference")
        for label, report in doc["panels"].items():
            expected = report["contrasts"][name + "-conditional"]["grade"]["delta"]
            actual = sum(r[label]["model"] - r[label]["rule"] for r in changes) / len(ids)
            if not math.isclose(actual, expected, abs_tol=1e-12):
                raise ValueError("Disagreements do not explain the mean difference")
    return dict(selection=doc["selection"], models=pin, coarse=counters, disagreements=details)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "test", "measure", "replay", "second"))
    p.add_argument("--root", type=Path, default=cut.ROOT)
    p.add_argument("--controls", type=Path, default=repair.ROOT)
    p.add_argument("--learned", type=Path, default=assess.ROOT)
    p.add_argument("--reset", type=Path, default=reset_test.ROOT)
    p.add_argument("--selection", type=Path, default=cut.SEAL)
    p.add_argument("--sha256")
    p.add_argument("--reset-sha256")
    p.add_argument("--archive", type=Path, default=cut.EVIDENCE)
    p.add_argument("--repairs", type=Path, default=dataset.FOLDER)
    p.add_argument("--repairs-sha256")
    p.add_argument("--episodes", type=Path, default=episode_archive.FOLDER)
    p.add_argument("--episodes-sha256")
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--differences",
        type=Path,
        help="Record the cases where the model and conditional cut differ",
    )
    p.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    second = a.stage == "second"
    replay = a.stage == "replay"
    if bool(a.sha256) != (a.stage != "select") or bool(a.reset_sha256) != second:
        p.error("Supply --sha256 after selection and --reset-sha256 only for second")
    if a.differences and not (replay or second):
        p.error("Use --differences with replay or second")
    if not 0 <= a.reserve_gb < 100000:
        p.error("Expected a finite disk reserve")
    report = a.report or Path("reports/one-cut-second.json" if second else "reports/one-cut.json")
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(a.workers) as worker:
        root = a.root
        if a.repairs_sha256:
            if not (second or replay):
                p.error("Only replay or second accepts --repairs-sha256")
            restored = published(Path(tmp), a.repairs, a.repairs_sha256)
            a.learned, a.controls = restored["evaluation"], restored["controls"]
        if a.episodes_sha256:
            if not second:
                p.error("Use --episodes-sha256 with second")
            a.reset = published(Path(tmp), a.episodes, a.episodes_sha256, episodes=True)[
                "evaluation"
            ]
        kwargs = {}
        if second:
            kwargs = dict(reset=a.reset, reset_sha=a.reset_sha256)
        if a.stage != "select":
            book = cut.locked(a.selection, a.sha256)
        if replay or second:
            root = Path(tmp) / "new"
            cut.restore(root, league.restore(a.archive), a.sha256)
        base = (root, a.controls, a.learned)
        with league.lock(root, verify=a.verify or a.stage not in ("select", "test")):
            if a.stage != "test":
                pool = worker if a.stage == "select" and not a.verify else None
                actual = cut.select(*base, pool, a.reserve_gb)
                if a.stage == "select":
                    league.ensure(a.selection, actual, verify=a.verify)
                    print(digest(a.selection))
                    return
                if actual != book:
                    raise ValueError("Changed candidate measurements or decisions")
            active = worker if a.stage == "test" and not a.verify else None
            rows = cut.play(*base, a.sha256, active, a.reserve_gb)
            if a.stage == "test":
                print("checked", len(rows))
                return
            data = cut.evidence(root, book, rows, a.sha256)
            if a.verify or replay or second:
                if data != league.restore(a.archive):
                    raise ValueError("Different launch records")
            else:
                league.store(a.archive, data)
            doc = cut.study(book, rows, a.sha256, a.learned, **kwargs)
            evaluation.publish(report, doc, verify_only=a.verify or replay)
            if a.differences:
                paths = differences(book, rows, doc, a.learned, **kwargs)
                league.ensure(a.differences, paths, verify=a.verify)
                print(paths["coarse"])
            print(doc["primary"])


if __name__ == "__main__":
    main()
