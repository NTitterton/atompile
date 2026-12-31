"""Align the six presented scores with the original options before aggregating."""

from __future__ import annotations

import gzip
import math
from collections import Counter
from pathlib import Path

from . import practice_compare as before
from . import practice_scores as first

s = first.s
PIN = "46008420876f035117c4c4e3f6d0af1c78411a73dafe964e73ea2102444da014"
CONFIG = Path("configs/six-orders.json")
PLAN = Path("reports/six-orders-inputs.json")
REPORT = Path("reports/six-orders-choices.json")
RAW = Path("reports/six-orders-choices.json.gz")
OUT = Path("reports/six-orders.json")
K = len(s.LETTERS)
N = sum(s.COUNT.values())
ORDERS = tuple(range(K))
GROUPS = tuple((i, i + 1) for i in range(0, K, 2))
MAX_BYTES = 12_000_000
SPECIALISTS = dict(mount="shims", repair="rebuild", exchange="sectors")


def config():
    raw = CONFIG.read_bytes()
    if first.sha(raw) != PIN:
        raise ValueError("Changed order experiment")
    cfg = s.parse(raw)
    if (
        cfg["version"] != "six-orders-1"
        or cfg["questions"] != N
        or cfg["events"] != s.COUNT
        or cfg["players"] != len(first.POLICIES)
        or cfg["orders"] != list(ORDERS)
        or cfg["groups"] != list(map(list, GROUPS))
        or cfg["prompts"] != N * K
        or cfg["decisions"] != N * K * len(first.POLICIES)
        or cfg["logits"] != cfg["decisions"] * K
        or cfg["passes"] != 2
        or cfg["batch"] != 1
        or cfg["controls"] != first.N
    ):
        raise ValueError("Wrong presentation schedule or costs")
    return cfg


def rotate(prompt, k):
    """Keep the suffix, including any draft outcomes, in its original position."""
    if type(k) is not int or k not in ORDERS or not isinstance(prompt, str):
        raise ValueError("Choose an order from zero through five")
    lines = prompt.split("\n")
    starts = [
        j
        for j in range(len(lines) - K + 1)
        if all(
            lines[j + i].startswith(ch + " ") and lines[j + i][2:].strip()
            for i, ch in enumerate(s.LETTERS)
        )
    ]
    if len(starts) != 1:
        raise ValueError("Expected exactly one group of six option rows")
    start = starts[0]
    source = lines[start : start + K]
    lines[start : start + K] = [ch + source[(j + k) % K][1:] for j, ch in enumerate(s.LETTERS)]
    return "\n".join(lines)


def questions():
    """Regenerate each view from its question, with no grader or submitted scores."""
    previous = first.questions()
    original = previous[:N]
    if (
        any(q["view"] != "original" for q in original)
        or Counter(q["event"] for q in original) != s.COUNT
        or len({q["id"] for q in original}) != N
    ):
        raise ValueError("Different original questions")
    controls = {q["id"]: q for q in previous[N:]}
    if set(controls) != {q["id"] for q in original if q["event"] != "forecast"}:
        raise ValueError("Incomplete rotated controls")
    result = []
    for k in ORDERS:
        for row in original:
            prompt = rotate(row["prompt"], k)
            if (
                k == 3
                and row["event"] != "forecast"
                and dict(row, view="rotated", prompt=prompt) != controls[row["id"]]
            ):
                raise ValueError("Failed half-turn control")
            result.append(dict(id=row["id"], event=row["event"], order=k, prompt=prompt))
    if len({q["prompt"] for q in result}) != N * K:
        raise ValueError("Duplicated presentation")
    return result


def align(vector, k):
    """z[j] is the score for the option at position j in the original order."""
    winner = first.choose(vector)
    if type(k) is not int or k not in ORDERS:
        raise ValueError("Different presentation")
    physical = (winner + k) % K
    ordered = [vector[(i - k) % K] for i in ORDERS]
    return physical, ordered


def combine(vectors):
    """Tie-breaking takes place in the displayed order for each call, then in the original order."""
    aligned = [align(v, k) for k, v in zip(ORDERS, vectors, strict=True)]
    physical = [p for p, _ in aligned]
    mean = [math.fsum(x) / K for x in zip(*(v for _, v in aligned), strict=True)]
    top = max(mean)
    return dict(
        physical=physical,
        letters=[(p - k) % K for k, p in enumerate(physical)],
        probabilities=[s.probability(r) for _, r in aligned],
        mean=mean,
        choice=mean.index(top),
        ties=mean.count(top),
        probability=s.probability(mean),
    )


def history(cfg):
    def pin(p):
        return cfg["sources"][str(p)]

    if first.sha(first.RAW.read_bytes()) != pin(first.RAW):
        raise ValueError("Different original archive")
    meta, data = first.load(pin(first.REPORT))
    first.verify_replay(meta, pin(first.REPORT), pin(first.REPLAY))
    if meta["models"] != cfg["models"]:
        raise ValueError("Different model roster")
    return meta, data


def pooled(panel):
    if len(panel) != K * N:
        raise ValueError("Incomplete player")
    return [combine(panel[i::N]) for i in range(N)]


def submitted(policy, group, rows):
    """A standard original-order submission that can also be scored by the 1.0 program."""
    if policy not in first.POLICIES or len(group) != N:
        raise ValueError("Missing player decisions")
    lines = []
    for row, v in zip(rows[:N], group, strict=True):
        q = dict(id=row["id"], answer=s.LETTERS[v["choice"]])
        if row["event"] == "forecast":
            q["probability"] = v["probability"]
        lines.append(first.encode(q))
    return b"\n".join(lines) + b"\n"


def validate(data, cfg, rows):
    old, original = history(cfg)
    if (
        set(data) != {"ids", "scores"}
        or data["ids"] != [[r["order"], r["id"]] for r in rows]
        or set(data["scores"]) != set(first.POLICIES)
    ):
        raise ValueError("Different questions, order or players")
    pos = {(k, i): j for j, (k, i) in enumerate(data["ids"])}
    controls = [pos[0 if view == "original" else 3, i] for view, i in original["ids"]]
    if len(set(controls)) != first.N:
        raise ValueError("Different control coverage")
    responses = {}
    for key in first.POLICIES:
        panel = data["scores"][key]
        group = pooled(panel)
        if first.encode([panel[i] for i in controls]) != first.encode(original["scores"][key]):
            raise ValueError("Original scores did not repeat")
        responses[key] = first.sha(submitted(key, group, rows))
    return dict(
        controls=len(controls) * len(responses) * K,
        decisions=len(rows) * len(responses),
        submissions=responses,
        previous=old["history"],
        history=first.sha(first.encode(data)),
    )


def guide(cfg):
    """Validate the prompt receipt without a checkpoint."""
    row = s.parse(PLAN.read_bytes())
    questions_in = questions()
    if (
        row["rule"] != PIN
        or row["prompts"] != first.sha(first.encode(questions_in))
        or row["source"] != first.sha(Path(__file__).read_bytes())
        or row["models"] != cfg["models"]
        or row["players"] != list(first.POLICIES)
        or len(row["plans"]) != len(GROUPS)
    ):
        raise ValueError("Changed inputs")
    for g, plan in zip(GROUPS, row["plans"], strict=True):
        if (
            plan["orders"] != list(g)
            or plan["mode"] != "six-orders"
            or plan["microbatch"] != 1
            or plan["final_batch"] != 1
            or plan["tokens"]["tokens"] != 241980
            or plan["tokens"]["longest"] != 380
            or plan["tokens"]["rows"] != N * 2
            or plan["tokens"]["width"] != 384
            or plan["alphabet"] != s.LETTERS
        ):
            raise ValueError("Wrong input layout")
    return row


def load(pin):
    cfg = config()
    plan = guide(cfg)
    rows = questions()
    raw = REPORT.read_bytes()
    if first.sha(raw) != pin:
        raise ValueError("Wrong score record")
    report = s.parse(raw)
    with gzip.open(RAW) as f:
        tape = f.read(MAX_BYTES + 1)
    if len(tape) > MAX_BYTES or first.sha(tape) != report["history"]:
        raise ValueError("Different score history")
    data = s.parse(tape)
    expected = validate(data, cfg, rows)
    if (
        first.encode(data) != tape
        or first.sha(PLAN.read_bytes()) != report["inputs"]
        or report["rule"] != PIN
        or report["archive"] != first.sha(RAW.read_bytes())
        or report["logits"] != cfg["logits"]
        or any(report[k] != v for k, v in expected.items())
    ):
        raise ValueError("Changed score receipt")
    check_runs(report["runs"], plan, data)
    return rows, data


def check_runs(runs, plan, data):
    if len(runs) != 2:
        raise ValueError("Repeat the entire comparison")
    for pass_number, entries in enumerate(runs):
        order = list(range(len(GROUPS)))
        if pass_number:
            order.reverse()
        if [r["group"] for r in entries] != order:
            raise ValueError("Incomplete or out-of-order traversal")
        for r in entries:
            j = r["group"]
            pos = slice(j * N * 2, (j + 1) * N * 2)
            digest = first.sha(first.encode({k: panel[pos] for k, panel in data["scores"].items()}))
            if (
                r["scores"] != digest
                or r["inputs"] != first.sha(first.encode(plan["plans"][j]))
                or r["traversal"] != pass_number
                or len(r["prefix"]["sha256"]) != 64
                or not math.isfinite(r["seconds"])
                or r["seconds"] <= 0
            ):
                raise ValueError("Different prediction group or execution")
            if pass_number and r["prefix"] != runs[0][j]["prefix"]:
                raise ValueError("Different frozen model state")


def decide(items, choices, pick):
    if pick == "pooled":
        answers = {k: (v["choice"], v["probability"]) for k, v in choices.items()}
    elif type(pick) is int and pick in ORDERS:
        answers = {k: (v["physical"][pick], v["probabilities"][pick]) for k, v in choices.items()}
    else:
        raise ValueError("Unknown score")
    if set(answers) != {r["id"] for r in items}:
        raise ValueError("Wrong prompts for the key")
    return answers


def contest(items, answers):
    """Use the existing primary quantity for each event and each individual question."""
    return {
        event: [
            s.one(q, answers[q["id"]])[before.PRIMARY[event]] for q in items if q["event"] == event
        ]
        for event in s.EVENTS
    }


def advantage(a, b):
    changes = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        mean=math.fsum(changes) / len(changes),
        wins=sum(c > 0 for c in changes),
        ties=changes.count(0),
        losses=sum(c < 0 for c in changes),
    )


def diagnostic(group):
    return dict(
        cases=len(group),
        constant_letter=sum(len(set(g["letters"])) == 1 for g in group),
        same_option=sum(len(set(g["physical"])) == 1 for g in group),
        top_ties=sum(g["ties"] > 1 for g in group),
        letters=[sum(g["letters"].count(j) for g in group) for j in ORDERS],
        option_counts=[sum(g["choice"] == j for g in group) for j in ORDERS],
    )


def average(values):
    return math.fsum(values) / len(values)


def read_player(items, rows, policy, panel):
    group = pooled(panel)
    d = {q["id"]: v for q, v in zip(rows[:N], group, strict=True)}
    answers = [decide(items, d, k) for k in ORDERS]
    final = decide(items, d, "pooled")
    raw = submitted(policy, group, rows)
    received, errors = s.submission(raw.splitlines(), items, "original")
    if errors or s.score(items, received) != s.score(items, final):
        raise ValueError("The standard grader got a different submission")
    for q in items:
        key = q["id"]
        if (
            received[key][0] != final[key][0]
            or q["event"] == "forecast"
            and received[key][1] != final[key][1]
        ):
            raise ValueError("Wrong submitted letter or probability")
    single = [contest(items, a) for a in answers]
    pooled_scores = contest(items, final)
    events = {}
    for event in s.EVENTS:
        orders = [average(values[event]) for values in single]
        scores = pooled_scores[event]
        events[event] = dict(
            metric=before.PRIMARY[event],
            by_order=orders,
            mean_single=average(orders),
            pooled=average(scores),
            versus_mean=average(scores) - average(orders),
            versus_original=advantage(scores, single[0][event]),
            **diagnostic([d[q["id"]] for q in items if q["event"] == event]),
        )

    def forecast(mapping):
        counts = [[0] * K for _ in ORDERS]
        for item in items:
            if item["event"] == "forecast":
                counts[item["truth"]][mapping[item["id"]][0]] += 1
        return dict(**s.score(items, mapping)["forecast"], confusion=counts)

    return dict(
        events=events,
        pooled=s.score(items, final),
        forecast=dict(individual=[forecast(a) for a in answers], pooled=forecast(final)),
        submission=first.sha(raw),
    ), pooled_scores


def contrast(details):
    paired = {}
    for event, family in SPECIALISTS.items():
        base = details["base"][event]
        pairs = {}
        for seed in first.SEEDS:
            keys = {role: details[f"{family}.{seed}-{role}"][event] for role in first.ROLES}
            pairs[str(seed)] = {
                **{role + "-base": advantage(val, base) for role, val in keys.items()},
                "league-supervised": advantage(keys["league"], keys["supervised"]),
                "league-direct": advantage(keys["league"], keys["direct"]),
            }
        paired[event] = dict(
            seeds=pairs,
            mean={
                k: average([p[k]["mean"] for p in pairs.values()])
                for k in next(iter(pairs.values()))
            },
        )
    return paired


def grade(pin):
    rows, data = load(pin)
    cfg = config()
    items = s.load(before.KEY, cfg["sources"][str(before.KEY)])
    if {q["id"]: q["event"] for q in items} != {r["id"]: r["event"] for r in rows}:
        raise ValueError("Wrong questions for this key")
    by_player = {}
    details = {}
    for name in first.POLICIES:
        by_player[name], details[name] = read_player(items, rows, name, data["scores"][name])
    source = by_player["base"]["forecast"]
    prev = source["individual"][0]["balanced_accuracy"]
    if prev != 0.5:
        raise ValueError("Wrong base forecast")
    primary = source["pooled"]["balanced_accuracy"]
    return dict(
        rule=PIN,
        record=pin,
        key=cfg["sources"][str(before.KEY)],
        per_decision=K,
        primary=dict(original=prev, pooled=primary, improved=primary > prev),
        paired=contrast(details),
        players=by_player,
    )
