"""Choose a tested static torque using frozen forecasts on familiar gears."""

from __future__ import annotations

import base64
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import sign_choices as policy
from . import tested_torque as trial
from .fetch import digest

p = policy.p
rules = policy.rules
CONFIG = Path("configs/torque-bids.json")
PIN = "9872a7f96e86b9792df721c9780aee0032a00706e4e1ee9e8462ee43197ca6a1"
BOARD = Path("reports/torque-bids-questions.json")
PICKS = Path("reports/torque-bids-choices.json")
TRUTH = Path("reports/tested-torque.json")
RESULT = Path("reports/torque-bids.json")
ARMS = ("loss", "original", "shared", "spring")
GRID = trial.GRID[:-1]
HISTORY = trial.GRID[-1]
GROUPS = (slice(0, 12), slice(12, 28))
BASELINES = ("frequency", "spring", "soft-band", "logistic", "measured")
DIRECTIONS = len(GRID) * len(ARMS) * p.COLS
CONTEXTS = DIRECTIONS * len(p.SHIFTS) // p.COLS


def locked(path, pin, limit=4_000_000):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing or too large")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Unregistered file " + path.name)
    return json.loads(raw)


def plan():
    cfg = locked(CONFIG, PIN, 8192)
    if (
        tuple(cfg["order"]) != ARMS
        or tuple(cfg["grid_pN_nm"]) != GRID
        or tuple(cfg["signs"]) != p.LABELS
        or p.LABELS != trial.steps.TAGS
        or cfg["mass_mDa"] != trial.MASS
        or HISTORY != 1070
        or len(set(ARMS)) != len(trial.ARMS) - 1
        or set(ARMS) != set(trial.ARMS) - {"shifted"}
    ):
        raise ValueError("Changed drawings or load schedule")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Changed torque input " + name)
    return cfg


def scale(value, level):
    return Fraction(value) * level / HISTORY


def proposal(row, level):
    if (
        type(level) is not int
        or level not in trial.GRID
        or row["mass_mDa"] != trial.MASS
        or row["nominal_pN_nm"] != HISTORY
    ):
        raise ValueError("Unexpected historical record")
    numbers = []
    prior = []
    for tag in p.LABELS:
        entry = row["directions"][tag]
        val = entry["estimate_mdeg"]
        if type(val) not in (float, int) or not 1 <= val < 90:
            raise ValueError("Invalid spring estimate")
        numbers.append(round(1000 * scale(val, level)))
        prior.append(
            int(
                entry["valid"]
                and entry["returns"]
                and 20 <= scale(entry["along_mdeg"], level) <= 40
            )
        )
    return dict(mass_mDa=trial.MASS, nominal_pN_nm=level, estimate_udeg=numbers), prior


def workload(cases):
    """Extend only the torque coordinate of the original feature map."""
    vals = []
    levels = []
    for row in cases:
        v = row["inputs"]
        a = v["estimate_udeg"]
        if (
            set(v) != {"mass_mDa", "nominal_pN_nm", "estimate_udeg"}
            or type(a) is not list
            or len(a) != p.COLS
            or any(type(t) is not int or not 1000 <= t < 100000 for t in a)
            or type(v["mass_mDa"]) is not int
            or v["mass_mDa"] != trial.MASS
            or type(v["nominal_pN_nm"]) is not int
            or v["nominal_pN_nm"] not in trial.GRID
        ):
            raise ValueError("Expected a torque case")
        vals.append(a)
        levels.append((v["nominal_pN_nm"] - HISTORY) / 195)
    if not vals:
        raise ValueError("Missing torque cases")
    a = np.asarray(vals, np.float64) / 1000
    margins = np.minimum(a - 20, 40 - a).clip(-6, 6)
    mass = np.full(len(a), (trial.MASS / 1000 - 122000) / 10000)
    common = np.column_stack((margins.mean(axis=1), margins.min(axis=1), mass, levels))
    r = margins.reshape(-1, 1)
    indicator = np.tile(np.eye(p.COLS), (len(a), 1))
    design = np.column_stack(
        (np.ones(len(r)), r, np.repeat(common, p.COLS, axis=0), indicator, indicator * r)
    )
    return margins, design


def panel():
    cfg = plan()
    names = trial.plan()["arms"]
    inputs = locked(p.PLAN, cfg["sources"][str(p.PLAN)])
    f = Path("reports/four-cuts.json")
    corpus = locked(f, cfg["sources"][str(f)])["results"]
    cases = []
    refs = []
    reference = {}
    training = inputs["training"]
    published = {row["name"]: row["inputs"] for row in training if row["source"] == "four-cuts"}
    for level in trial.GRID:
        for arm in ARMS:
            name = names[arm]
            values, history = proposal(corpus[name], level)
            row = dict(arm=arm, name=name, inputs=values)
            if level == HISTORY:
                if values != published[name]:
                    raise ValueError("Different historical inputs")
                reference[arm] = row
            else:
                cases.append(row)
                refs.append(history)
    old = list(reference.values())
    if not all(
        np.array_equal(x, y) for x, y in zip(workload(old), rules.readouts(old), strict=True)
    ):
        raise ValueError("Historical features differ")
    beta, freq = rules.fit(training)
    m, design = workload(cases)
    controls = {
        "frequency": np.full_like(m, freq),
        "spring": (m >= 0).astype(float),
        "soft-band": rules.bernoulli(m),
        "logistic": rules.bernoulli(design @ beta).reshape(m.shape),
        "measured": np.asarray(refs, dtype=float),
    }
    return cases, old, controls


def tobytes(logits, j):
    """Encode complete blocks in canonical name and row order."""
    if type(j) is not int or j not in (0, 1) or set(logits) != set(policy.order(False)):
        raise ValueError("Missing model or group")
    part = GROUPS[j]
    n = (part.stop - part.start) * len(p.SHIFTS)
    tape = {}
    for key in policy.order(False):
        z = logits[key]
        if (
            not isinstance(z, np.ndarray)
            or z.dtype != np.float32
            or z.shape != (n, 2 * p.COLS)
            or not np.isfinite(z).all()
        ):
            raise ValueError("Invalid score array")
        tape[key] = base64.b64encode(z.astype("<f4").tobytes()).decode("ascii")
    return tape


def arrays(tape, j):
    group = {
        k: np.frombuffer(base64.b64decode(v, validate=True), "<f4").reshape(-1, 2 * p.COLS)
        for k, v in tape.items()
    }
    if tobytes(group, j) != tape:
        raise ValueError("Noncanonical logits")
    return group


def aggregate(raw):
    x = rules.physical(raw)
    mean = x.mean(axis=1)
    return mean, np.ptp(x, axis=1).mean()


def bid(values):
    """One level per drawing. Give zero for abstention. Never infer monotonicity."""
    x = np.asarray(values)
    if (
        x.shape != (len(GRID) * len(ARMS), p.COLS)
        or x.dtype.kind not in "fi"
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or np.any(x > 1)
    ):
        raise ValueError("Expected 224 probabilities")
    good = (x >= 0.5).all(1).reshape(len(GRID), len(ARMS))
    return {
        k: max((load for load, ok in zip(GRID, good[:, i], strict=True) if ok), default=0)
        for i, k in enumerate(ARMS)
    }


def choices(cases, controls, blocks):
    if set(blocks) != {"0", "1"} or set(controls) != set(BASELINES):
        raise ValueError("Incomplete forecast inputs")
    bank = [arrays(blocks[str(j)], j) for j in range(2)]
    data = {k: np.concatenate([b[k] for b in bank]) for k in bank[0]}
    margins, _ = workload(cases)
    reshape = np.array([p.sequence(s) for s in p.SHIFTS])
    m = margins[:, reshape].reshape(-1, p.COLS)
    base = np.tile(data["base"], (1, 2))
    forecast = {"base": rules.bernoulli(policy.game.split(base)[0])}
    weights = {}
    for phase in p.STAGES:
        for seed in p.SEEDS:
            k = f"{phase}-{seed}"
            v = np.concatenate([data[role + "-" + k] for role in policy.ROLES], axis=1)
            f, i = policy.game.policies(v, base, m)
            forecast[k] = rules.bernoulli(f)
            weights[k] = np.exp(i)
        for dest in forecast, weights:
            dest[phase] = np.mean([dest[f"{phase}-{s}"] for s in p.SEEDS], axis=0)
    probs = dict(controls)
    challenge = {}
    ranges = {}
    for part, now, out in (("forecaster", forecast, probs), ("inspector", weights, challenge)):
        spans = {}
        for name, v in now.items():
            scores, spread = aggregate(v)
            if part == "inspector" and np.abs(scores.sum(1) - 1).max() > 1e-12:
                raise ValueError("Invalid probe probabilities")
            out[name] = scores
            spans[name] = round(float(spread), 11)
        # Ensemble the unrounded per-seed forecasts after folding the four views.
        # Keep the per-view ensemble above solely to measure presentation spread.
        for phase in p.STAGES:
            out[phase] = np.mean([out[f"{phase}-{s}"] for s in p.SEEDS], axis=0)
        ranges[part] = spans
    rounded = {k: v.round(11).tolist() for k, v in probs.items()}
    votes = {k: bid(v) for k, v in rounded.items()}
    for level in (0, *GRID):
        votes["constant-" + str(level)] = dict.fromkeys(ARMS, level)
    return dict(
        probabilities=rounded,
        inspector={k: v.round(11).tolist() for k, v in challenge.items()},
        ranges=ranges,
        bids=votes,
    )


def score_bids(values, offers):
    """All-or-none payment. Require explicit abstentions so invalid attempts stand out."""
    if (
        set(values) != set(ARMS)
        or set(offers) != set(ARMS)
        or any(type(p) is not int or p not in (0, *GRID) for p in offers.values())
    ):
        raise ValueError("One tested load or abstention is required for each gear")
    optimal = {k: max(v, default=0) for k, v in values.items()}
    credited = {k: b if b in values[k] else 0 for k, b in offers.items()}
    return dict(
        credited=credited,
        mean_pN_nm=sum(credited.values()) / len(ARMS),
        failed=sum(v != 0 and not credited[k] for k, v in offers.items()),
        abstained=sum(v == 0 for v in offers.values()),
        best=sum(offers[k] == optimal[k] for k in ARMS),
        regret_pN_nm=sum(optimal.values()) - sum(credited.values()),
    )


def targets(source, panel):
    """The only import of new force outcomes."""
    measured = locked(TRUTH, source)
    cfg = plan()
    if (
        measured["version"] != "tested-torque-1"
        or measured["runner"] != cfg["sources"]["scripts/workshop/tested_torque.py"]
        or measured["code"]["src/atompile/tested_torque.py"]
        != cfg["sources"]["src/atompile/tested_torque.py"]
        or len(panel) != DIRECTIONS // p.COLS
        or measured["protocol"] != trial.PIN
        or measured["baseline_checks"] != 24
        or measured["attempts"] != 320
        or set(measured["directions"]) != set(trial.jobs())
    ):
        raise ValueError("Different force panel")
    lines = []
    accepted = {a: [] for a in ARMS}
    for i, (level, a) in enumerate((n, a) for n in GRID for a in ARMS):
        row = panel[i]
        if row["arm"] != a or row["inputs"]["nominal_pN_nm"] != level:
            raise ValueError("Reordered proposals")
        signed = measured["directions"][a + "-" + str(level)]
        record = trial.at_level(signed)
        if (
            any(type(signed[tag]["passed"]) is not bool for tag in p.LABELS)
            or record != measured["ratings"][a][str(level)]
        ):
            raise ValueError("Missing or changed force result")
        lines.append([int(signed[tag]["passed"]) for tag in p.LABELS])
        if record["passes"] == 8:
            accepted[a].append(level)
    return np.array(lines), accepted


def grade(signed, accepted, methods):
    votes = {k: score_bids(accepted, v) for k, v in methods["bids"].items()}
    difference = votes["league"]["mean_pN_nm"] - votes["logistic"]["mean_pN_nm"]
    error = {k: (np.asarray(x) - signed) ** 2 for k, x in methods["probabilities"].items()}
    expected = {
        k: float(np.mean((np.asarray(x) * error["league"]).sum(1)))
        for k, x in methods["inspector"].items()
    }
    return dict(
        accepted=accepted,
        oracle=score_bids(accepted, {a: max(v, default=0) for a, v in accepted.items()}),
        primary_pN_nm=difference,
        results=votes,
        brier={k: float(x.mean()) for k, x in error.items()},
        challenged_error=expected,
        uniform_error=float(error["league"].mean()),
    )


def source():
    paths = (
        Path("src/atompile/torque_bids.py"),
        Path("src/nanollm/workshop/torque_bids.py"),
        Path("scripts/workshop/torque_bids.py"),
    )
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Expected original reader, GPU runner and CLI")
    return {str(path): digest(path) for path in paths}


def write(path, value, limit):
    data = p.encode(value)
    if len(data) > limit or path.is_symlink():
        raise ValueError("Unsafe receipt")
    with path.open("xb") as f:
        f.write(data)


def stamp(value):
    return hashlib.sha256(p.encode(value)).hexdigest()


def fingerprint(x):
    return isinstance(x, str) and len(x) == 64 and all(v in "0123456789abcdef" for v in x)


def board(pin):
    """Verify the public questions and historical fit on a CPU without weights."""
    doc = locked(BOARD, pin, 200_000)
    cfg = plan()
    cases, _, _ = panel()
    refs = cfg["sources"]
    tokens = locked(p.TOKENS, refs[str(p.TOKENS)])["groups"]["train"]["0"]
    job = doc["training"]
    if (
        doc["version"] != "torque-bids-questions-1"
        or doc["protocol"] != PIN
        or doc["source"] != source()
        or p.encode(doc["cases"]) != p.encode(cases)
        or doc["labels"] != list(p.LABELS)
        or doc["shifts"] != list(p.SHIFTS)
        or doc["tokenizer"] != tokens["tokenizer"]
        or doc["revision"] != tokens["revision"]
        or doc["microbatch"] != tokens["microbatch"]
        or doc["final_batch"] != p.GROUP
        or job["protocol"] != p.PIN
        or job["plan"] != refs[str(p.PLAN)]
        or job["training"] != refs[str(p.FIT)]
        or any(job["code"][k] != v for k, v in policy.source().items())
        or len(doc["groups"]) != 2
    ):
        raise ValueError("Unexpected torque questions")
    for item, n in zip([doc["control"], *doc["groups"]], (16, 48, 64), strict=True):
        if (
            item["vocabulary"] != tokens["tokens"]["vocabulary"]
            or item["used"] != 255
            or item["width"] != 384
            or item["queries"] != p.COLS
            or item["tokens"] != n * 255
            or item["rows"] != n
            or item["bytes"] != n * 384 * 2880 * 2
            or not all(fingerprint(item[k]) for k in ("inputs", "positions", "prompts"))
        ):
            raise ValueError("Changed context width")
    return doc


def context(pin, doc, i):
    return dict(
        protocol=PIN,
        board=pin,
        mode="torque",
        part=i,
        revision=doc["revision"],
        tokenizer=doc["tokenizer"],
        microbatch=doc["microbatch"],
        final_batch=doc["final_batch"],
        tokens=doc["groups"][i],
    )


def inspect(note, pin, doc, i, reverse, data):
    prefix = note["prefix"]
    if (
        not fingerprint(prefix["sha256"])
        or prefix["plan"] != context(pin, doc, i)
        or note["order"] != policy.order(reverse)
        or note["raw"] != stamp(data)
        or not 0 < prefix["seconds"] <= note["seconds"] < float("inf")
    ):
        raise ValueError("Changed run or logits")


def receipt(pin, doc, blocks, runs):
    rows, _, controls = panel()
    if (
        len(runs) != 4
        or set(blocks) != {"0", "1"}
        or len({j["prefix"]["sha256"] for j in runs}) != 2
    ):
        raise ValueError("Expect two distinct prefixes, replayed twice")
    for pos, i in enumerate((0, 1, 1, 0)):
        inspect(runs[pos], pin, doc, i, pos >= 2, blocks[str(i)])
        if runs[pos]["prefix"]["sha256"] != runs[-pos - 1]["prefix"]["sha256"]:
            raise ValueError("Changed prefix")
    return dict(
        version="torque-bids-choices-1",
        protocol=PIN,
        board=pin,
        scores=CONTEXTS * len(policy.order(False)) * p.COLS * 2,
        blocks=blocks,
        runs=runs,
        decisions=choices(rows, controls, blocks),
    )


def recover(pin, picks):
    questions = board(pin)
    vote = locked(PICKS, picks, 1_000_000)
    rebuilt = receipt(pin, questions, vote["blocks"], vote["runs"])
    if p.encode(rebuilt) != PICKS.read_bytes():
        raise ValueError("Changed forecasts")
    return questions["cases"], rebuilt["decisions"]


def result(pin, picks, truth):
    rows, methods = recover(pin, picks)
    signed, accepted = targets(truth, rows)
    return dict(
        version="torque-bids-1",
        protocol=PIN,
        board=pin,
        choices=picks,
        measurements=truth,
        signs=DIRECTIONS,
        **grade(signed, accepted, methods),
    )
