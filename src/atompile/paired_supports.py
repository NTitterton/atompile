"""Pick four common restorations for each pair of cut patterns, without stiffness data."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from . import restored_paths as inventory
from .fetch import digest

cut = inventory.cut
stamp, encode = inventory.stamp, inventory.encode
PIN = "2333f92f12b1dd532c0b087cd5a8b53dd08d0712b7d3cbf977541c5a4fe98a54"
CONFIG = Path("configs/paired-supports.json")
QUESTIONS = Path("reports/support-questions.json")
TRAINING = Path("reports/support-training.json")
TOKENS = Path("reports/support-tokens.json")
FIT = Path("reports/support-fit.json")
PICKS = Path("reports/support-choices.json")
RAW = Path("reports/support-logits.json.gz")
RESULT = Path("reports/paired-supports.json")
SCALE = cut.SCALE
FLOOR = -10 * SCALE
AXES = ("04", "15", "26", "37")
SHIFTS = (0, 1, 2, 3)
SEEDS = (2731503, 2731504, 2731505)
STAGES = ("supervised", "fixed", "league")
ROLES = ("design", "challenge")
HOLDOUT = 15
BATCH = 16
CAPS = {"train": 256, "test": 96}
SALT = "paired-supports-1"
SOURCE = "4fc419594e607c0be7b8f9a5250182ea99a03b61cf5336b9871bd5a1c14e97c4"
LIMIT = 3_000_000


def settings():
    cfg = inventory.read(CONFIG, PIN, 20_000)
    if (
        cfg["version"] != SALT
        or cfg["salt"] != SALT
        or cfg["caps"] != CAPS
        or cfg["holdout"] != HOLDOUT
        or cfg["optimizer"]["batch"] != BATCH
        or tuple(cfg["axes"]) != AXES
        or AXES != cut.service.PAIRS
        or tuple(cfg["orders"]) != SHIFTS
        or tuple(cfg["seeds"]) != SEEDS
        or tuple(cfg["stages"]) != STAGES
        or tuple(cfg["roles"]) != ROLES
        or cfg["nominal_pN_nm"] != cut.TORQUE
        or cfg["mass_mDa"] != inventory.MASS
        or cfg["parent"] != cut.START
        or cfg["size"] != {"width": 384, "micro": 4, "per_group": 384}
    ):
        raise ValueError("Different paired layout trial")
    for k, sha in cfg["sources"].items():
        path = Path(k)
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError("Changed source " + k)
    return cfg


def part(key):
    return "test" if HOLDOUT in key else "train"


def sequence(shift):
    if type(shift) is not int or shift not in SHIFTS:
        raise ValueError("Unexpected shift")
    return tuple((i + shift) % 4 for i in SHIFTS)


def order(count, seed, epoch, phase):
    if (
        type(count) is not int
        or not 0 < count <= 8 * CAPS["train"]
        or count % BATCH
        or seed not in SEEDS
        or phase not in STAGES
        or type(epoch) is not int
        or not 0 <= epoch < 4
    ):
        raise ValueError("Invalid training schedule")
    bank = list(range(count))
    purpose = "teach" if phase == "supervised" else "game"
    random.Random(int(stamp([SALT, purpose, seed, epoch]), 16)).shuffle(bank)
    return [bank[i : i + BATCH] for i in range(0, count, BATCH)]


def layouts(f, rows):
    """The matching code is given only edit IDs and geometry eligibility."""
    counts = Counter()
    groups = defaultdict(set)
    seen = set()
    for path, eligible in rows:
        if len(f["chains"][inventory.REMOVALS + path[-1]][1]) != 8:
            continue
        key = tuple(path[:5])
        if len(path) != 6 or tuple(path) in seen or type(eligible) is not bool:
            raise ValueError("Expected distinct six-path trials")
        seen.add(tuple(path))
        counts[key] += 1
        if eligible:
            groups[key].add(path[-1])
    if (
        len(counts) != 902
        or len(seen) != 25492
        or min(counts.values()) != 26
        or max(counts.values()) != 31
    ):
        raise ValueError("Missing eight-carbon placements")
    return {mode: {key: groups[key] for key in counts if part(key) == mode} for mode in CAPS}


def match(groups, mode, cap):
    """No layout appears twice. Candidate ranking needs no estimated responses."""
    if (
        type(cap) is not int
        or cap <= 0
        or cap % 2
        or mode not in CAPS
        or cap > CAPS[mode]
        or any(part(k) != mode for k in groups)
    ):
        raise ValueError("Crossed the holdout or changed cap")
    available = [k for k, v in groups.items() if len(v) >= 4]
    keys = sorted(available, key=lambda k: (stamp([SALT, "layout", mode, k]), k))
    used = set()
    menus = []
    for i, a in enumerate(keys):
        if a in used:
            continue
        choices = []
        for j in range(i + 1, len(keys)):
            b = keys[j]
            if b in used:
                continue
            shared = groups[a] & groups[b]
            if len(shared) >= 4:
                choices.append((len(set(a) & set(b)), -len(shared), j))
        if not choices:
            continue
        b = keys[min(choices)[-1]]
        shared = groups[a] & groups[b]
        menu = sorted(shared, key=lambda n: (stamp([SALT, "menu", mode, a, b, n]), n))
        used.update((a, b))
        menus.append((a, b, menu[:4]))
    keep = min(cap, 2 * (len(menus) // 2))
    counts = dict(
        layouts=len(groups),
        eligible=sum(map(len, groups.values())),
        can_choose=len(available),
        unmatched=len(available) - len(used),
        pairs=len(menus),
        dropped_pairs=len(menus) - keep,
        retained=keep,
    )
    return menus[:keep], counts


def inputs(f, removed, menu):
    """Stable geometry features for the public prompts. Exclude carbon IDs and solutions."""
    if (
        len(removed) != 5
        or list(removed) != sorted(set(removed))
        or len(menu) != 4
        or len(set(menu)) != 4
        or any(type(i) is not int or not 0 <= i < 20 for i in removed)
        or any(type(i) is not int or not 0 <= i < 77 for i in menu)
    ):
        raise ValueError("Different draft or options")

    def feature(row):
        _, sites, angle, radius, z, e = row
        return [len(sites), angle, radius, z, e]

    cuts = [feature(f["chains"][i]) for i in removed]
    fills = [feature(f["chains"][inventory.REMOVALS + i]) for i in menu]
    if sum(x[0] for x in cuts) != 32 or any(x[0] != 8 for x in fills):
        raise ValueError("Incorrect restoration size")
    twists = [
        round(1000 * f["angles_mdeg"][key]) for axis in AXES for key in (axis + "+", axis + "-")
    ]
    return dict(cuts=cuts, fills=fills, twists_udeg=twists)


def targets(f, row):
    """Integer margin units. A missing stiffness is always the worst possible label."""
    level = row["k_A2"]
    if row["status"] != "eligible":
        raise ValueError("An invalid option was offered")
    if level is None:
        if row["margin"] is not None:
            raise ValueError("Margin without stiffness")
        return [FLOOR] * 4
    cut.edge.units({"k_A2": level})
    result = []
    for axis, a, b in zip(AXES, f["k_A2"], level, strict=True):
        angles = [f["angles_mdeg"][axis + sign] * (a / b) for sign in ("+", "-")]
        m = min(cut.service.margin(x) for x in angles)
        result.append(round(SCALE * m))
    if row["margin"] != min(result):
        raise ValueError("Inconsistent signed minimum")
    return [min(-FLOOR, max(FLOOR, v)) for v in result]


def project(f, rows):
    groups = layouts(f, ((row["paths"], row["status"] == "eligible") for row in rows))
    counts = {}
    questions = {}
    for mode, cap in CAPS.items():
        pairs, counts[mode] = match(groups[mode], mode, cap)
        if len(pairs) < 2:
            raise ValueError("Too few matched layouts")
        questions[mode] = [
            dict(
                id=f"{mode}-{j:03d}-{side}",
                removed=list(key),
                menu=menu,
                inputs=inputs(f, key, menu),
            )
            for j, (a, b, menu) in enumerate(pairs)
            for side, key in enumerate((a, b))
        ]
    return questions, counts


def labels(rows, cases, f, mode):
    """Read only complete menus from the requested partition."""
    index = {tuple(row["paths"]): row for row in rows}
    bank = []
    for q in cases:
        if part(q["removed"]) != mode or not q["id"].startswith(mode + "-"):
            raise ValueError("Mixed labels")
        chosen = [index[(*q["removed"], i)] for i in q["menu"]]
        bank.append(dict(id=q["id"], margins=[targets(f, y) for y in chosen]))
    return bank


def build(pin):
    cfg = settings()
    f, rows = inventory.locked(pin)
    if stamp(f) != SOURCE:
        raise ValueError("Changed input bank")
    cases, counts = project(f, rows)
    questions = dict(
        version="support-questions-1",
        protocol=PIN,
        inventory=pin,
        features=f,
        code=digest(Path(__file__)),
        panels=cases,
        counts=counts,
        axes=cfg["axes"],
    )
    examples = dict(
        version="support-training-1",
        protocol=PIN,
        questions=stamp(questions),
        training=labels(rows, cases["train"], f, "train"),
    )
    return questions, examples


def validate(q, t):
    """This is the model's only input check. It does not open the inventory archive."""
    settings()
    if (
        q["version"] != "support-questions-1"
        or q["code"] != digest(Path(__file__))
        or q["protocol"] != PIN
        or stamp(q["features"]) != SOURCE
        or q["axes"] != list(AXES)
        or set(q["panels"]) != set(CAPS)
        or set(q["counts"]) != set(CAPS)
        or t["version"] != "support-training-1"
        or t["protocol"] != PIN
        or t["questions"] != stamp(q)
    ):
        raise ValueError("Different question packet")
    seen = set()
    for mode, cap in CAPS.items():
        rows = q["panels"][mode]
        if (
            not 4 <= len(rows) <= 2 * cap
            or len(rows) % 4
            or len(rows) != 2 * q["counts"][mode]["retained"]
        ):
            raise ValueError("Expected full pairs and batches")
        for i, row in enumerate(rows):
            key = row["removed"]
            if (
                set(row) != {"id", "removed", "menu", "inputs"}
                or row["id"] != f"{mode}-{i // 2:03d}-{i % 2}"
                or tuple(key) in seen
                or part(key) != mode
                or row["menu"] != rows[i ^ 1]["menu"]
                or row["inputs"] != inputs(q["features"], key, row["menu"])
            ):
                raise ValueError("Invalid matched pair")
            seen.add(tuple(key))
    for item, query in zip(t["training"], q["panels"]["train"], strict=True):
        if (
            set(item) != {"id", "margins"}
            or item["id"] != query["id"]
            or len(item["margins"]) != 4
            or any(
                len(v) != 4 or any(type(z) is not int or not FLOOR <= z <= -FLOOR for z in v)
                for v in item["margins"]
            )
        ):
            raise ValueError("Invalid training labels")


def locked(questions, training):
    q = inventory.read(QUESTIONS, questions, LIMIT)
    t = inventory.read(TRAINING, training, LIMIT)
    validate(q, t)
    return q, t
