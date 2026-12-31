"""Export small, original-index deletion tables for the sixteen-digit gear programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import one_inspection as study
from atompile.fetch import digest
from nanollm.workshop import tooth_patterns as patterns

teeth = patterns.m
pin = "ea0950cf3e2323e11849db7fe4331753e911226643671c0b8b43df5f62e303cd"
OUT = Path("reports/tooth-recipe.json")


def description():
    if study.PLAN.is_symlink() or digest(study.PLAN) != pin:
        raise ValueError("Expected the original roster of inspection drawings")
    words = json.loads(study.PLAN.read_bytes())["drafts"]
    if len(words) != study.EVAL or len(set(words)) != study.EVAL:
        raise ValueError("Changed starting gears")
    intact, _, _ = teeth.rows.material("H16")
    _, base, driver = teeth.base()
    bands = teeth.paths()
    controls = [str(i) * 16 for i in range(4)] + ["0123" * 4] + words[:32]
    for k in words[:2]:
        controls.extend(study.game.edits(k)[1:])
    if len(set(controls)) != 133:
        raise ValueError("Incomplete reference set")
    samples = {}
    for index, name in enumerate(controls):
        pair, doc = patterns.assembly(name)
        if (
            teeth.f.signature(pair.driver) != teeth.f.signature(driver)
            or doc["mass_mDa"] != teeth.MASS
        ):
            raise ValueError("Different driver or mass")
        samples[name] = teeth.f.signature(pair.follower)
        if index % 20 == 0:
            print(index, "of", len(controls), name, flush=True)
    return dict(
        version="tooth-recipe-1",
        source="mooreth/Diamond_Machine_Parts",
        source_revision="31d160c0a70598eb1a60697d1df93352579ee3c3",
        library="gear-bodies",
        selection=pin,
        generator={
            m.__name__: digest(Path(m.__file__))
            for m in (patterns, teeth, teeth.carve, teeth.c, teeth.s)
        },
        driver=teeth.f.signature(driver),
        follower=teeth.f.signature(intact),
        body=teeth.BODY,
        pair_mDa=teeth.MASS,
        cap_A=teeth.carve.LENGTH,
        mask=list(teeth.MASKS),
        ring=[[[int(v) for v in row[m]] for m in teeth.MASKS] for row in bands],
        core=base.tolist(),
        references=samples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    args = parser.parse_args()
    if OUT.is_symlink() or OUT.exists() != (args.mode == "verify"):
        parser.error("Record a fresh recipe or verify an existing one")
    record = description()
    data = (
        json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    if args.mode == "record":
        with OUT.open("xb") as stream:
            stream.write(data)
    if data != OUT.read_bytes():
        raise ValueError("Changed deletion table or reference structure")
    print(digest(OUT), len(data), len(record["core"]), len(record["references"]))


if __name__ == "__main__":
    main()
