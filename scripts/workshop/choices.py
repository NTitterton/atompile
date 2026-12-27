"""Read the three public repair training tables and build an offline decision explorer."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import joint_archive
from nanollm.rival import archive, game, program
from nanollm.workshop import contrast, study

SHA = "355ea569e1a5dd57588cbfc83d4f6266c315604a4ccf82c8f562d76e8b02771f"
TEMPLATE = Path(__file__).with_suffix(".html")
OUT = Path("examples/data/self-play.html")


def fields(code, probabilities):
    """Check the action against all six distributions. Keep only sampled probabilities."""
    chosen = program.Edit.parse(code)
    out = []
    for target, row, legal in zip(chosen.values, probabilities, program.domains(), strict=True):
        if (
            len(row) != 61
            or not math.isclose(math.fsum(row), 1.0, abs_tol=1e-6)
            or any(
                not math.isfinite(p) or p < 0 or p > 1 or (i not in legal and p != 0)
                for i, p in enumerate(row)
            )
            or row[target] <= 0
        ):
            raise ValueError("Unsupported choice or invalid probability")
        out.append(float(f"{row[target]:.5g}"))
    return out


def compressed(row):
    mask = sum(1 << program.FAULTS.index(k) for k in row["failed"])
    if row["admissible"] != (mask == 0):
        raise ValueError("Wrong failed tests")
    return [
        mask,
        *[
            round(row[k], 6) if row[k] is not None else None
            for k in (
                "credit",
                "peak_reaction_nn",
                "min_r_over_sigma",
                "peak_phase_teeth",
                "utility",
            )
        ],
    ]


def pack(parent, children, launches):
    """Preserve the same simulator inputs and grades for parent and all four proposals."""
    key = parent["id"]
    children = sorted(children, key=lambda x: x["candidate"])
    contrast.decision(parent, children)
    stress = game.Installation(**parent["installation"])
    options = []
    for i, candidate in enumerate([parent, *children]):
        build = game.Build(**candidate["build" if i else "parent"])
        rows = launches[(key, i)]
        group = [joint_archive.measure(r) for r in rows]
        if list(archive.launches(key, i, build, stress, group, study.settings()["league"])) != rows:
            raise ValueError("Edited trial or physical setup")
        stats = game.report(group)
        if (
            candidate["passed"] != stats["passed"]
            or candidate["grade"] != stats["grade"]
            # Two platforms differed by up to 2 ULP in the shaping term.
            # Display the saved reward and always select on its exact value.
            or not math.isclose(
                candidate["reward"], stats["training"], rel_tol=0.0, abs_tol=math.ulp(1.0)
            )
        ):
            raise ValueError("Changed training reward")
        code = candidate.get("code")
        if i == 0:
            if parent["diagnosis"] != program.diagnosis(group):
                raise ValueError("Changed first fault")
        elif (int(code[:3]) == parent["diagnosis"]) != candidate["correct_diagnosis"]:
            raise ValueError("Wrong diagnosis target")
        options.append(
            dict(
                build=build.program,
                code=code,
                prob=fields(code, candidate["probabilities"]) if i else None,
                score=round(candidate["grade"], 9),
                reward=round(candidate["reward"], 9),
                advantage=round(candidate["advantage"], 9) if i else None,
                tests=[compressed(r) for r in rows],
            )
        )
    if max(range(5), key=lambda j: [parent, *children][j]["reward"]) != parent["choice"]:
        raise ValueError("Winner does not maximize training reward")
    header, sep, suffix = parent["prompt"].partition("\nA pass requires ")
    if not sep or not suffix:
        raise ValueError("Changed prompt layout")
    return dict(
        id=key,
        prompt=header,
        count=parent["input_tokens"],
        diagnosis=parent["diagnosis"],
        kept=parent["choice"],
        options=options,
    ), sep + suffix


def data(path):
    db = Snapshot(path, sha256=SHA)

    def rows(name):
        return [r for page in db.batches(name, "train") for r in page.to_pylist()]

    parents, replies = rows("decisions"), rows("replies")
    training = contrast.analyze(parents, replies)["total"]
    cfg = study.settings()["league"]
    siblings = defaultdict(list)
    launches = defaultdict(list)
    for r in replies:
        siblings[r["id"]].append(r)
    for r in rows("launches"):
        launches[r["id"], r["candidate"]].append(r)
    items = []
    common = set()
    previous = {}
    for p in sorted(parents, key=lambda r: (r["round"], r["lane"])):
        lane = p["lane"]
        if p["round"] and previous[lane] != p["parent"]:
            raise ValueError("Broken parent chain")
        previous[lane] = p["selected"]
        item, suffix = pack(p, siblings[p["id"]], launches)
        common.add(suffix)
        items.append(item)
    if len(common) != 1 or len(siblings) != len(items) or len(launches) != 5 * len(items):
        raise ValueError("Unexpected rows or instructions")
    return dict(
        manifest=SHA,
        rounds=cfg["rounds"],
        lanes=cfg["lanes"],
        summary=training,
        faults=program.FAULTS,
        suffix=common.pop(),
        items=items,
    )


def render(doc):
    template = TEMPLATE.read_text()
    if template.count("{{GAME}}") != 1:
        raise ValueError("Expected one payload")
    raw = json.dumps(doc, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("{{GAME}}", raw).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/repairs"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = data(a.dataset)
    built = render(doc)
    if a.verify:
        if a.out.read_bytes() != built:
            raise ValueError("Different training decisions or viewer")
    else:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        with a.out.open("xb") as f:
            f.write(built)
    print(a.out, digest(a.out), len(built), "bytes", len(doc["items"]), "decisions")


if __name__ == "__main__":
    main()
