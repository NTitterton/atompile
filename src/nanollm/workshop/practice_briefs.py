"""Build fixed practice briefs from installation inputs and published drawings.

This module never opens terminal test outcomes. The lightest-gear exercise
deliberately supplies a table of public measurements to interpret. The
diameter exercise only supplies measurements on the larger reference rim.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from atompile import compliance, rebuild_game, sectors
from atompile.fetch import digest
from atompile.snapshot import Snapshot

from . import rebuild_inputs as rebuild
from . import sector_inputs as sector

SETTINGS = Path("configs/machine-practice.json")
PIN = "1d4bb8fd7ad8cba2c81edd812263b804a650eaa400959dfd8014a125d0184666"
LETTERS = "ABCDEF"
HOME = Path("examples/benchmark")
QUESTIONS = HOME / "questions.jsonl"
SHIFTED = HOME / "rotated.jsonl"
RAW = Path("reports/practice-inputs.json.gz")
REPORT = Path("reports/practice-questions.json")
SHIMS = Path("artifacts/experiments/shims")
REBUILD = Path("artifacts/experiments/rebuild")
STOCK = ("output", "light", "diameter")
LEGACY = ("mount", "repair", "exchange")
LABELS = (
    "qualified",
    "unseated",
    "slipped",
    "collision",
    "completed but failed the motion checks",
    "over the input allowance alone",
)
DRIVES = ("speed", "torque", "both")


def read(path):
    return json.loads(path.read_bytes())


def report(k):
    return read(Path("reports") / (k + ".json"))


def rules(k):
    return read(Path("configs") / (k + ".json"))


def settings():
    if digest(SETTINGS) != PIN:
        raise ValueError("Different practice plan")
    cfg = read(SETTINGS)
    if (
        cfg["alphabet"] != LETTERS
        or cfg["order_shift"] != 3
        or cfg["seed"] != 2732901
        or any(digest(Path(k)) != v for k, v in cfg["inputs"].items())
    ):
        raise ValueError("Practice data changed")
    return cfg


def encode(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def shuffled(salt, values):
    return sorted(values, key=lambda x: hashlib.sha256(encode([2732901, salt, x])).digest())


def permutation(rotated):
    if type(rotated) is not bool:
        raise ValueError("Choose an order")
    return (3, 4, 5, 0, 1, 2) if rotated else tuple(range(6))


def question(r, rotated=False):
    indices = permutation(rotated)
    text = r["text"].splitlines()
    slots = [
        i for i, line in enumerate(text) if len(line) > 2 and line[0] in LETTERS and line[1] == " "
    ]
    if "".join(text[i][0] for i in slots) != LETTERS:
        raise ValueError("Expected six options on separate lines")
    if r["event"] == "forecast" and rotated:
        raise ValueError("Fixed forecast categories")
    options = [text[i][1:] for i in slots]
    for i, letter, j in zip(slots, LETTERS, indices, strict=True):
        text[i] = letter + options[j]
    return dict(
        id=r["id"],
        event=r["event"],
        view="rotated" if rotated else "original",
        prompt="\n".join(text),
    )


def public(records, rotated=False):
    return [question(r, rotated) for r in records if not rotated or r["event"] != "forecast"]


def printed(records, rotated=False):
    return b"".join(encode(q) + b"\n" for q in public(records, rotated))


def line(event, i, header, items, data):
    if len(items) != 6:
        raise ValueError("Wrong number of choices")
    rows = [letter + " " + text for letter, (_, text) in zip(LETTERS, items, strict=True)]
    return dict(
        id=f"{event}.{i:03d}",
        event=event,
        data=data,
        options=[x for x, _ in items],
        text="\n".join([*header, *rows, "Answer with one letter."]),
    )


def constrained(event, i, header, options, data):
    items = shuffled([event, i, "rows"], options)
    slot = shuffled([event, "none", i // 6], range(6))[i % 6]
    items.insert(slot, (None, "None of these qualifies"))
    return line(event, i, header, items, data)


def cap(percent):
    return "122701.6512" if percent == 90 else "136335.168"


def output(plan, cfg):
    names = [k for k in cfg["bodies"] if plan[k]["within_envelope"]]
    for i in range(48):
        service = DRIVES[i % 3]
        budget = (90, 100)[(i // 3) % 2]
        choices = shuffled(["output", i, "pairs"], names)[:5]
        loads = shuffled(["output", i, "brakes"], cfg["loads_pN_nm"])
        rows = []
        for name, load in zip(choices, loads, strict=True):
            p = plan[name]
            q = dict(body=name, load=load, mass_mDa=p["mass_mDa"], moment_Da_A2=p["moment_Da_A2"])
            rows.append((q, f"{p['mass_mDa'] / 1000:.3f} {p['moment_Da_A2']:.1f} {load}"))
        intro = [
            f"Maximize guaranteed mean brake torque with moving mass at most {cap(budget)} Da. All designs fit the same box.",
            "Rigid S8 driver, H16 follower with identical teeth. Spacing 81.5 Å, axial -5.75 Å, register 5. Pitch 42 ps.",
            f"Require {dict(speed='prescribed speed', torque='steady half-load torque', both='both speed and steady half-load torque')[service]}.",
            "Each design must pass all 8 teeth, both directions, moving and stopped starts, at both 5 and 1.25 fs. Run 16 pitches, 8 nN and 80 eV limits.",
            "Use the lowest mean torque over all required starts. The viscous brake rating is at nominal speed.",
            "Pair Da, follower inertia Da Å², brake pN nm.",
        ]
        yield constrained("output", i, intro, rows, dict(service=service, budget=budget))


def known_measurements():
    readings = {}
    cfg = rules("compliance")
    original = report("five-loads-plan")["drawings"]
    for source in ("compliance", "lighter-response"):
        record = report(source)
        for key, rows in record["readings"].items():
            mark = compliance.assess(cfg, rows)
            if mark != record["judgments"][key] or key in readings:
                raise ValueError("Changed cycle decision")
            intact = not any(item["contacts"][k] for item in rows for k in ("lost_bonds", "inner"))
            readings[key] = dict(
                mass_mDa=(
                    original[key]["mass_mDa"]
                    if source == "compliance"
                    else record["drawings"][key]["pair_mDa"]
                ),
                low=round(min(mark["loaded_mdeg"]), 3),
                high=round(max(mark["loaded_mdeg"]), 3),
                rotation=round(max(mark["return_mdeg"]), 5),
                distance=round(max(mark["return_site_A"]), 7),
                valid=int(not mark["invalid"] and intact),
            )
            if static_pass(readings[key]) != (mark["status"] == "passed"):
                raise ValueError("Rounding affects an answer")
    if len(readings) != 23:
        raise ValueError("Different starting inventory")
    return readings


def static_pass(row):
    return (
        row["valid"] == 1
        and row["low"] >= 20
        and row["high"] <= 40
        and row["rotation"] <= 0.2
        and row["distance"] <= 0.001
    )


def light(known):
    for i in range(48):
        keys = shuffled(["light", i, "bodies"], known)[:5]
        rows = []
        for key in keys:
            q = known[key]
            rows.append(
                (
                    dict(q, body=key),
                    f"{q['mass_mDa'] / 1000:.3f} {q['low']} {q['high']} {q['rotation']} {q['distance']} {q['valid']}",
                )
            )
        intro = [
            "Pick the lightest compliant gear pair from two load and release cycles at ±1000 pN nm.",
            "All four signed deflections must be 20 to 40 mdeg. Maximum errors on return are 0.2 mdeg and 0.001 Å. Limits inclusive.",
            "Require intact contacts and reliable numerical convergence (last column 1).",
            "Total Da, smallest and largest deflection in mdeg, worst return in mdeg and Å, valid flag.",
        ]
        yield constrained("light", i, intro, rows, {})


def diameter(plan, cfg, known):
    for i in range(48):
        budget = (90, 100)[i % 2]
        masks = shuffled(["diameter", i, "masks"], cfg["minimum_masks"])[:4]
        bodies = cfg["bodies"]
        names = [f"{m}.{b}" for m, b in zip(masks, bodies, strict=True)]
        names.append("963." + shuffled(["diameter", i, "control"], bodies)[0])
        choices = []
        for name in names:
            r = plan[name]
            old = known[r["name"]]
            v = r["diameters_A"][1]
            q = dict(body=name, diameter_A=v, mask=r["mask"], mass_mDa=r["mass_mDa"], previous=old)
            choices.append(
                (
                    q,
                    f"{v:.4f} {r['mass_mDa'] / 1000:.3f} {r['mask']} {old['low']} {old['high']} {old['valid']}",
                )
            )
        intro = [
            f"Pick the smallest compliant H16 follower with total pair mass at most {cap(budget)} Da. Break diameter ties by lower mass then lower mask number.",
            "The isolated follower must give 20 to 40 mdeg under ±1000 pN nm twice and return within 0.2 mdeg and 0.001 Å with intact bonds and reliable convergence.",
            "The last three columns describe the SAME INTERIOR with the old mask 963, including its original validity flag. Use them as a clue for the new teeth.",
            "Swept diameter Å, pair Da, mask, old min and max deflection in mdeg, old validity.",
        ]
        yield constrained("diameter", i, intro, choices, dict(budget=budget))


def forecast(plan, cfg):
    rows = [(name, j) for name in cfg["bodies"] for j in cfg["tooth_indices"]]
    sites = shuffled("forecast", rows)
    modes = shuffled(
        "mode", [(driver, start) for driver in cfg["drivers"] for start in cfg["conditions"]]
    )
    for i, (body, tooth) in enumerate(sites):
        load = cfg["loads_pN_nm"][i % 5]
        driver, start = modes[i % 8]
        part = plan[body]
        intro = [
            "Predict the rigid gear launch outcome. Use the first applicable physical status. Count a completed run over budget only if it passes the motion checks.",
            f"S8 driver and H16 follower, tooth mask {0 if body == 'intact' else 963}. Pair mass {part['mass_mDa'] / 1000:.3f} Da. Follower inertia {part['moment_Da_A2']:.1f} Da Å².",
            f"Tooth {tooth}. Spacing 81.5 Å, offset -5.75 Å, register 5. Start {start.replace('_', ' ')}.",
            f"Drive at {'prescribed speed' if driver == 'speed' else 'steady half-load torque'}. Pitch 42 ps, 16 pitches, nominal brake {load} pN nm. Step 1.25 fs.",
            "Require speed tracking, clearance, mesh and reactions up to 8 nN. Limit input to 80 eV.",
        ]
        yield line(
            "forecast",
            i,
            intro,
            list(enumerate(LABELS)),
            dict(body=body, tooth=tooth, start=start, load=load, drive=driver),
        )


def pick(event, data, n):
    if len(data) != n:
        raise ValueError("Wrong installation pool")
    for i, k in enumerate(shuffled(event, data)[:48]):
        yield dict(
            id=f"{event}.{i:03d}",
            event=event,
            options=list(range(6)),
            data=dict(source=k),
            text=data[k],
        )


def shims(source=SHIMS):
    db = Snapshot(source, sha256=settings()["shims_manifest"])
    select = {}
    for part in db.batches("games", "test", columns=["id", "stage", "prompt"]):
        for v in part.to_pylist():
            if v["stage"] == "test":
                select[v["id"]] = v["prompt"]
    yield from pick("mount", select, 256)


def repairs(drafts):
    yield from pick(
        "repair",
        {
            f"test.{i:04d}": rebuild_game.prompt(site, draft)
            for i, (site, draft) in enumerate(drafts)
            if not all(draft)
        },
        353,
    )


def repair_inputs(folder, manifest):
    if manifest is None:
        return rebuild.drafts(folder)
    db = Snapshot(folder, sha256=manifest)
    drafts = []
    for part in db.batches("games", "test", columns=["stage", "installation", "feedback"]):
        for v in part.to_pylist():
            if v["stage"] == "test":
                drafts.append((v["installation"], v["feedback"]))
    if len(drafts) != 384:
        raise ValueError("Different Rebuild panel")
    return drafts


def exchanges():
    tasks = sector.read(sector.MOVES)["test"]
    yield from pick("exchange", {q["id"]: sectors.prompt(sectors.observe(q)) for q in tasks}, 440)


def check(cases):
    cfg = settings()
    if Counter(r["event"] for r in cases) != cfg["counts"] or len({r["id"] for r in cases}) != len(
        cases
    ):
        raise ValueError("Incorrect practice case counts")
    all_text = []
    for rotated in (False, True):
        items = public(cases, rotated)
        for q in items:
            if not q["prompt"] or "<|" in q["prompt"]:
                raise ValueError("Invalid text")
            all_text.append(q["prompt"])
    if len(set(all_text)) != 672:
        raise ValueError("Repeated question")
    for kind in STOCK:
        counts = Counter(q["options"].index(None) for q in cases if q["event"] == kind)
        if set(counts.values()) != {8} or len(counts) != 6:
            raise ValueError("Abstention location unbalanced")
    return dict(
        items=len(cases), questions=len(all_text), events=cfg["counts"], shift=cfg["order_shift"]
    )


def build(shims_path=SHIMS, rebuild_path=rebuild.r.ROOT, manifest=None):
    settings()
    plan = report("five-loads-plan")["drawings"]
    cfg = rules("five-loads")
    known = known_measurements()
    cases = [
        *output(plan, cfg),
        *light(known),
        *diameter(report("small-rim-plan")["drawings"], rules("small-rim"), known),
        *forecast(plan, cfg),
        *shims(shims_path),
        *repairs(repair_inputs(rebuild_path, manifest)),
        *exchanges(),
    ]
    check(cases)
    return cases


def sha(data):
    return hashlib.sha256(data).hexdigest()


def receipt(cases):
    plan = check(cases)
    return dict(
        version="practice-questions-1",
        settings=PIN,
        script=digest(Path(__file__)),
        history=sha(encode(cases)),
        original=sha(printed(cases)),
        rotated=sha(printed(cases, True)),
        **plan,
    )


def recover(seal):
    import gzip

    if digest(REPORT) != seal:
        raise ValueError("Expected the published practice questions")
    meta = read(REPORT)
    for k, file in (("original", QUESTIONS), ("rotated", SHIFTED)):
        if digest(file) != meta[k]:
            raise ValueError("Changed prompt list")
    with gzip.open(RAW) as f:
        raw = f.read(1_000_001)
    if len(raw) > 1_000_000 or sha(raw) != meta["history"]:
        raise ValueError("Wrong practice observations")
    items = json.loads(raw)
    if receipt(items) != meta:
        raise ValueError("Changed questions")
    return items
