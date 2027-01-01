"""The five-brake design challenge. Fill two missing cuts on a fixed-mass wheel."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from . import cold_ring as previous
from . import cut_loads as loads
from .fetch import digest

s, g = previous.s, previous.g
PIN = "88e38c32909588462cb477232395b84e634227105076731ef29aa8575a393a27"
CFG = Path("configs/five-brake-design.json")
CONTROL = Path("reports/brake-controls.json")
PLAN = Path("reports/brake-drawings.json")
FIT = Path("reports/brake-training.json")
TEST = Path("reports/brake-test.json")
REGULAR = Path("reports/brake-rims.json")
PANELS = ("train", "test", "repeat")
REPORTS = dict(zip(PANELS, (FIT, TEST, REGULAR), strict=True))
PAIRS = tuple(combinations(range(16), 2))
SIZES = dict(zip(PANELS, (1920, 480, 120), strict=True))
DRAWINGS = dict(zip(PANELS, (30720, 7680, 1129), strict=True))
ACTIONS = tuple("".join(ch) for ch in product("0123", repeat=2))
BLOCK = 8
SEED = 270101107
SCALE = 1_000_000
REFERENCE = "0" * 16
LIMIT = 4_000_000
ARCHIVE = 73_000_000


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def stamp(data):
    return hashlib.sha256(encode(data)).hexdigest()


def fingerprint(key):
    return type(key) is str and len(key) == 64 and not set(key) - set("0123456789abcdef")


def read(path, pin, limit=LIMIT, *, packed=False):
    if (
        not fingerprint(pin)
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > limit
        or digest(path) != pin
    ):
        raise ValueError("Missing or changed " + path.name)
    with gzip.open(path, "rb") if packed else path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized " + path.name)
    doc = json.loads(data)
    if encode(doc) != data:
        raise ValueError("Noncanonical " + path.name)
    return doc


def archive(path):
    return path.with_name(path.name + ".gz")


def settings():
    if CFG.is_symlink() or not CFG.is_file() or digest(CFG) != PIN:
        raise ValueError("Different design protocol")
    cfg = json.loads(CFG.read_bytes())
    panel, rig, study = cfg["panels"], cfg["drawing"], cfg["measure"]
    if (
        cfg["version"] != "five-brake-design-1"
        or rig["sites"] != 16
        or rig["free"] != 2
        or rig["values"] != "0123"
        or rig["choices"] != len(ACTIONS)
        or rig["pairs"] != len(PAIRS)
        or rig["mass_mDa"] != loads.MASS
        or rig["span_A"] != 81.5
        or rig["axial_A"] != -5.75
        or panel["seed"] != SEED
        or panel["regular"] != REFERENCE
        or panel["per_pair"] != [SIZES[k] // len(PAIRS) for k in PANELS]
        or any(panel[k] != SIZES[k] for k in PANELS)
        or panel["block"] != BLOCK
        or panel["drawings"] != list(DRAWINGS.values())
        or tuple(panel["methods"]) != PANELS
        or study["openings"] != 16
        or study["starts"] != s.N
        or study["fields"] != [2, 2]
        or study["screen_fs"] != 20
        or study["fine_fs"] != [5, 1.25]
        or study["scale"] != SCALE
        or tuple(study["brakes_pN_nm"]) != loads.LOADS
        or study["repetitions"] != 2
    ):
        raise ValueError("Changed drawing, panel or measurement")
    for path, pin in cfg["sources"].items():
        file = Path(path)
        if file.is_symlink() or not file.is_file() or digest(file) != pin:
            raise ValueError("Changed input " + path)
    return cfg


def pattern(word, pair):
    s.number(word)
    if (
        type(pair) is not tuple
        or len(pair) != 2
        or any(type(n) is not int for n in pair)
        or pair not in PAIRS
    ):
        raise ValueError("Expected two ordered cut positions")
    digits = list(word)
    digits[pair[0]] = "X"
    digits[pair[1]] = "Y"
    return "".join(digits)


def holes(draft):
    if (
        type(draft) is not str
        or len(draft) != 16
        or draft.count("X") != 1
        or draft.count("Y") != 1
        or draft.index("X") >= draft.index("Y")
        or set(draft) - set("0123XY")
    ):
        raise ValueError("Two ordered holes required")
    return draft.index("X"), draft.index("Y")


def complete(draft, code):
    holes(draft)
    if code not in ACTIONS:
        raise ValueError("Expected a two-digit code")
    return draft.replace("X", code[0]).replace("Y", code[1])


def choices(draft):
    holes(draft)
    return [draft.replace("X", a).replace("Y", b) for a, b in ACTIONS]


def propose(rng, pair, past, blocked, used, rejected):
    for _ in range(1_000):
        item = pattern(s.name(rng.getrandbits(32)), pair)
        if item.count("0") >= 12:
            rejected["regular"] += 1
            continue
        words = choices(item)
        if any(s.number(w) in blocked for w in words):
            rejected["balance"] += 1
            continue
        keys = {previous.cycle(w) for w in words}
        if not keys.isdisjoint(past):
            rejected["history"] += 1
        elif len(keys) != 16 or not keys.isdisjoint(used):
            rejected["related"] += 1
        else:
            used.update(keys)
            return item
    raise ValueError("Insufficient eligible patterns")


def names(drafts, split):
    if split not in PANELS or len(drafts) != SIZES[split] or len(set(drafts)) != len(drafts):
        raise ValueError("Incomplete panel")
    if Counter(map(holes, drafts)) != dict.fromkeys(PAIRS, SIZES[split] // len(PAIRS)):
        raise ValueError("Uneven exposure of the tooth pairs")
    words = list(dict.fromkeys(word for draft in drafts for word in choices(draft)))
    if len(words) != DRAWINGS[split] or (
        split == "repeat" and drafts != [pattern(REFERENCE, pair) for pair in PAIRS]
    ):
        raise ValueError("Wrong completion inventory")
    return words


def audit(drafts, past, blocked):
    """Independently verify rotation separation after assigning the random families."""
    if set(drafts) != set(PANELS):
        raise ValueError("Missing brake panel")
    seen = set()
    overview = {}
    for split in PANELS:
        words = names(drafts[split], split)
        keys = {int(min(w[i:] + w[:i] for i in range(16)), 4) for w in words}
        if (
            any(s.number(w) in blocked for w in words)
            or not keys.isdisjoint(seen)
            or split != "repeat"
            and (
                len(keys) != len(words)
                or not keys.isdisjoint(past)
                or any(w.count("0") >= 14 for w in words)
            )
        ):
            raise ValueError("Unbalanced, related or previously used random completion")
        seen.update(keys)
        overview[split] = dict(
            sha256=stamp(words), drawings=len(words), rotations=len(keys), prior=len(keys & past)
        )
    return overview


def draw(past, blocked, controls, screen):
    if not fingerprint(controls) or not fingerprint(screen):
        raise ValueError("Need the controller and historical exclusions")
    used = set()
    rejected = Counter(regular=0, balance=0, history=0, related=0)
    rng = random.Random(SEED)
    drafts = {}
    for split in PANELS[:2]:
        pairs = list(PAIRS) * (SIZES[split] // len(PAIRS))
        rng.shuffle(pairs)
        drafts[split] = [propose(rng, pair, past, blocked, used, rejected) for pair in pairs]
    drafts["repeat"] = [pattern(REFERENCE, pair) for pair in PAIRS]
    return dict(
        version="brake-drawings-1",
        protocol=PIN,
        calibration=controls,
        earlier=screen,
        eligibility=digest(Path(__file__)),
        excluded=stamp(sorted(past)),
        balance=stamp(sorted(blocked)),
        rejected=dict(rejected),
        seed=SEED,
        drafts=drafts,
        inventory=audit(drafts, past, blocked),
    )
