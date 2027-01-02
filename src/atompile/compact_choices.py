"""Read fixed GPT-OSS choices under compact attention and count exact reversals."""

from __future__ import annotations

import json
from pathlib import Path

from . import marker_arithmetic as probe
from . import separate_choices as previous
from .fetch import digest

s, p, d = previous.study, previous.p, previous.d
paired = previous.paired
VERSION = "compact-choices-1"
CFG = Path("configs/compact-cuts.json")
PIN = "2d0b18c454c435d57f1d808a9e24e143bd5f385059897743160982bde9ca91ae"
REPORT = Path("reports/compact-choices.json")
RAW = d.archive(REPORT)
SCORES = Path("reports/compact-scores.json")
CLI = Path("scripts/workshop/compact_choices.py")
SOLVER = Path("src/nanollm/workshop/compact_choices.py")
KERNEL = Path("src/nanollm/workshop/branch_attention.py")
MODEL = Path("src/nanollm/workshop/separate_choices.py")
N, PLAYERS, READOUTS = previous.N, previous.PLAYERS, previous.READOUTS
LIMIT = previous.LIMIT


def settings(*, grading=False):
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed compact inference protocol")
    cfg = json.loads(CFG.read_bytes())
    if (
        cfg["version"] != VERSION
        or cfg["questions"] != N
        or tuple(cfg["views"]) != s.VIEWS
        or tuple(cfg["roles"]) != p.ROLES
        or tuple(cfg["stages"]) != p.STAGES
        or cfg["alternatives"] != p.COLS
        or cfg["adapters"] != len(PLAYERS) - 1
        or cfg["logits_per_marker"] != 2
        or cfg["readouts_per_traversal"] != READOUTS
        or cfg["reversal_pairs"] * 4 != READOUTS
    ):
        raise ValueError("Different trained comparison")
    names = ("sources", "grading") if grading else ("sources",)
    for key in names:
        for item, sha in cfg[key].items():
            file = Path(item)
            if file.is_symlink() or digest(file) != sha:
                raise ValueError("Changed input " + item)
    return cfg


def require(pin, fit):
    """Keep the full readout conditional on the earlier numerical test."""
    cfg = settings()
    if fit != cfg["sources"][str(s.FIT)]:
        raise ValueError("Only the six player groups from Separate Cuts")
    record = d.read(probe.OUT, pin)
    passed = probe.check(record)
    if (
        passed["success"] is not True
        or record["source"]["code"]["nanollm.workshop.branch_attention"] != digest(KERNEL)
        or record["source"]["probe"] != cfg["sources"]["src/nanollm/workshop/marker_arithmetic.py"]
    ):
        raise ValueError("First require a passed compact arithmetic check from this kernel")
    return record["source"]


def files_used():
    return dict(
        kernel=digest(KERNEL),
        solver=digest(SOLVER),
        script=digest(CLI),
        policy=digest(Path(__file__)),
        study=PIN,
    )


def check_job(job, training):
    source = require(job["arithmetic"], job["fit"])
    files = files_used()
    if (
        job["protocol"] != s.PIN
        or job["source"] != digest(Path(previous.__file__))
        or job["tokens"] != training["plan"]["prompts"]
        or job["weights"] != previous.expected(training)
        or job["code"]["nanollm.workshop.separate_choices"] != digest(MODEL)
        or job["runtime"] != source
        or files != {key: job[key] for key in files}
    ):
        raise ValueError("Different weights, numerical method or prediction code")


def aligned(checks, groups):
    """Compare restored activations immediately before the last layer."""
    required = {str(i) for i in range(previous.BLOCKS)}
    for records in checks.values():
        if set(records) != required or any(
            not d.fingerprint(v["prefix"]["aligned"]) for v in records.values()
        ):
            raise ValueError("Missing hidden-state checks")
        for i, meta in enumerate(groups):
            item = records[str(i)]["prefix"]
            if meta["view"] != "reversed" and item["sha256"] != item["aligned"]:
                raise ValueError("Only restore the complete reversal")
    hashes = [
        {k: v["prefix"]["aligned"] for k, v in checks[phase].items()}
        for phase in ("forward", "reverse")
    ]
    if hashes[0] != hashes[1]:
        raise ValueError("The two passes disagree on aligned states")

    def spans(view):
        return {
            meta["part"]: hashes[0][str(i)] for i, meta in enumerate(groups) if meta["view"] == view
        }

    a, b = spans("shuffled"), spans("reversed")
    if set(a) != {0, 1} or set(b) != set(a):
        raise ValueError("Require both halves of the shuffled and reversed views")
    return [a[i] == b[i] for i in (0, 1)]


def assess(reversal):
    raw = reversal["raw"]
    if raw["scores"] * 4 != READOUTS or set(raw["players"]) != set(PLAYERS):
        raise ValueError("Require both digit scores on every option and player")
    exact = raw["bit_changes"] == 0
    moves = reversal["decisions"]
    if exact and any(
        row["identical"] != N or row["other_changes"]
        for role in moves.values()
        for row in role.values()
    ):
        raise ValueError("Inconsistent decisions under a bitwise match")
    return exact


def receipt(job, groups, raw, checks, archive):
    panels, model = previous.fitted(job["fit"])
    check_job(job, model)
    if panels != groups or not d.fingerprint(archive):
        raise ValueError("Changed test prompts or score digest")
    values = paired.verify(job, groups, PLAYERS, raw, checks)
    before_last = aligned(checks, groups)
    choices, reversal = previous.decide(values)
    return dict(
        version=VERSION,
        job=job,
        checks=checks,
        raw=archive,
        readouts=READOUTS,
        questions=N,
        choices=choices,
        reversal=reversal,
        plan=model["plan"]["questions"],
        prefix_matches=before_last,
        primary=assess(reversal),
    )


def locked(pin):
    doc = d.read(REPORT, pin)
    raw = d.read(RAW, doc["raw"], LIMIT, packed=True)
    job = doc["job"]
    expected = receipt(job, previous.fitted(job["fit"])[0], raw, doc["checks"], doc["raw"])
    if d.encode(doc) != d.encode(expected):
        raise ValueError("Changed decision or readout evidence")
    return doc
