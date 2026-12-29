"""Offline event scores for the public machine practice set. Standard library only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "machine-answers-1"
RECEIPT = "0cae5470beff5c361b679e22690029a0821515550eeaf90b87eb4cc10cff2985"
LETTERS = "ABCDEF"
ORDERS = ("original", "rotated")
OPTIMIZE = ("output", "light", "diameter")
GAMES = ("mount", "repair", "exchange")
EVENTS = (*OPTIMIZE, "forecast", *GAMES)
BASELINES = ("first", "uniform", "rule", "oracle")
COUNT = {event: 96 if event == "forecast" else 48 for event in EVENTS}


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeated JSON field")
    return data


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def invalid_number(value):
    raise ValueError("Nonfinite value")


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_number)


def field(answer, forecast):
    """Preserve invalid responses as misses, including malformed probabilities."""
    allowed = (
        ({"id", "answer"}, {"id", "answer", "probability"}) if forecast else ({"id", "answer"},)
    )
    if not isinstance(answer, dict) or set(answer) not in allowed:
        return None
    label = answer["answer"]
    if type(label) is not str or len(label) != 1 or label not in LETTERS:
        return None
    p = answer.get("probability", float(label == "A"))
    if type(p) not in (int, float) or not 0 <= p <= 1 or not finite(p):
        return None
    return LETTERS.index(label), float(p)


def physical(i, view):
    if type(i) is not int or not 0 <= i < 6 or view not in ORDERS:
        raise ValueError("Unknown option or view")
    return (i + (3 if view == "rotated" else 0)) % 6


def submission(lines, items, view):
    """One answer per ID. Lines with no usable ID cannot displace another answer."""
    if view not in ORDERS:
        raise ValueError("Unknown view")
    universe = {
        q["id"]: q["event"] for q in items if view == "original" or q["event"] != "forecast"
    }
    grouped = defaultdict(list)
    errors = Counter()
    for n, raw in enumerate(lines):
        if n >= max(4096, len(items) * 4):
            raise ValueError("Too many lines")
        try:
            if len(raw) > 4096:
                raise ValueError("Oversized row")
            row = parse(raw)
            if not isinstance(row, dict) or type(row.get("id")) is not str:
                raise ValueError("Invalid ID")
        except (ValueError, TypeError, RecursionError, UnicodeDecodeError):
            errors["unreadable_lines"] += 1
            continue
        name = row["id"]
        if name not in universe:
            errors["unrecognized_ids"] += 1
        else:
            grouped[name].append(field(row, universe[name] == "forecast"))
    answers = {}
    for key in universe:
        values = grouped[key]
        if len(values) != 1:
            errors["duplicates" if values else "missing"] += 1
        elif values[0] is None:
            errors["invalid"] += 1
        else:
            j, p = values[0]
            answers[key] = physical(j, view), p
    return answers, dict(sorted(errors.items()))


def probability(logits):
    if len(logits) != 6 or not all(finite(v) for v in logits):
        raise ValueError("Expected six finite logits")
    m = max(logits)
    return math.exp(logits[0] - m) / math.fsum(math.exp(v - m) for v in logits)


def service(bits):
    if len(bits) != 8 or any(type(b) is not int or b not in (0, 1) for b in bits):
        raise ValueError("Expected eight pass bits")
    return 0.5 * int(all(bits)) + sum(bits) / 16


def best(item):
    event = item["event"]
    if event == "forecast":
        return [item["truth"]]
    choices = item["choices"]
    if event in OPTIMIZE:
        ok = [i for i, u in enumerate(choices) if u["qualified"]]
        if not ok:
            return [next(i for i, q in enumerate(choices) if q["none"])]
        rank = min(choices[i]["rank"] for i in ok)
        return [i for i in ok if choices[i]["rank"] == rank]
    if event in GAMES:
        target = max(service(q["passed"]) for q in choices)
        return [i for i, q in enumerate(choices) if service(q["passed"]) == target]
    raise ValueError("Unknown event")


def validate(data):
    if data.get("version") != VERSION or data.get("receipt") != RECEIPT:
        raise ValueError("Use the answer key for this version of the questions")
    items = data["items"]
    if Counter(q["event"] for q in items) != COUNT or {q["id"] for q in items} != {
        f"{k}.{i:03d}" for k, n in COUNT.items() for i in range(n)
    }:
        raise ValueError("Wrong number of problems")
    for q in items:
        event = q["event"]
        if q["id"].split(".")[0] != event or len(q["choices"]) != 6 or not best(q):
            raise ValueError("Malformed answer key")
        physical(q["rule"], "original")
        if event == "forecast":
            physical(q["truth"], "original")
        elif event in OPTIMIZE:
            choices = q["choices"]
            if sum(x["none"] for x in choices) != 1 or any(
                x["none"] and x["qualified"] for x in choices
            ):
                raise ValueError("Wrong null option")
            for option in choices:
                ok = option["qualified"]
                if (
                    type(ok) is not bool
                    or type(option["none"]) is not bool
                    or ok != (option["rank"] is not None)
                ):
                    raise ValueError("Inconsistent eligibility")
                if ok and (not option["rank"] or any(not finite(x) for x in option["rank"])):
                    raise ValueError("Missing physical objective")
        elif event == "repair":
            service(q["draft"])
    return items


def rate(a, n):
    return a / n if n else None


def valid_rows(answers, q, method, view):
    """Include missing answers. A random policy has six equally weighted actions."""
    if method == "uniform":
        return [(j, 1 / 6) for j in range(6)]
    if method == "first":
        i = physical(0, view)
    elif method == "oracle":
        i = best(q)[0]
    elif method == "rule":
        i = q["rule"]
    elif method is None:
        return [answers.get(q["id"])]
    else:
        raise ValueError("Unknown control")
    return [(i, float(i == 0))]


def optimization(q, i):
    selected = None if i is None else q["choices"][i]
    offered = any(x["qualified"] for x in q["choices"])
    eligible = bool(selected and selected["qualified"])
    record = dict(
        offered=int(offered),
        qualified=int(eligible),
        correct_none=int(not offered and i in best(q)),
        declined=int(bool(selected and selected["none"])),
        picked_invalid_design=int(bool(selected and not selected["none"] and not eligible)),
    )
    if eligible:
        leader = q["choices"][best(q)[0]]
        record["mass_Da"] = selected["mass_mDa"] / 1000
        if q["event"] == "output":
            record.update(
                floor_pN_nm=selected["floor_pN_nm"],
                minimum_power_nW=selected["minimum_power_nW"],
                peak_input_eV=selected["peak_input_eV"],
            )
        if q["event"] == "diameter":
            record["diameter_A"] = selected["diameter_A"]
        record["primary_regret"] = selected["rank"][0] - leader["rank"][0]
    return record


def forecast(q, i, p):
    label = q["truth"]
    truth = int(label == 0)
    return dict(
        true_pass=truth,
        true_fail=1 - truth,
        correct_pass=int(truth and i == 0),
        correct_fail=int(not truth and i is not None and i != 0),
        squared_error=1.0 if i is None else (p - truth) ** 2,
    )


def game(q, i):
    selected = None if i is None else q["choices"][i]
    bits = [0] * 8 if selected is None else selected["passed"]
    record = dict(
        perfect=int(all(bits)),
        fraction=sum(bits) / 8,
        game=service(bits),
        possible=int(any(all(t["passed"]) for t in q["choices"])),
    )
    if q["event"] == "repair":
        draft = q["draft"]
        record.update(
            installed=int(selected is not None and selected["installed"] != 0),
            draft=service(draft),
            gain=service(bits) - service(draft),
            new_passes=sum(b > a for a, b in zip(draft, bits, strict=True)),
            new_failures=0
            if selected is None
            else sum(b < a for a, b in zip(draft, bits, strict=True)),
            forfeited_passes=sum(draft) if selected is None else 0,
        )
    return record


def one(q, answer):
    i, p = answer if answer is not None else (None, None)
    event = q["event"]
    if event in OPTIMIZE:
        extra = optimization(q, i)
    elif event == "forecast":
        extra = forecast(q, i, p)
    else:
        extra = game(q, i)
    return dict(valid=int(i is not None), optimal=int(i in best(q)), **extra)


def summarize(event, total, n):
    d = dict(
        cases=n,
        valid=total["valid"],
        exact_best=total["optimal"],
        exact_best_rate=total["optimal"] / n,
    )
    if event in OPTIMIZE:
        n_pass = total["qualified"]
        physicals = {
            "output": (
                "floor_pN_nm",
                "mass_Da",
                "minimum_power_nW",
                "peak_input_eV",
                "primary_regret",
            ),
            "light": ("mass_Da", "primary_regret"),
            "diameter": ("diameter_A", "mass_Da", "primary_regret"),
        }
        d.update(
            solvable=total["offered"],
            qualified=n_pass,
            feasible_when_available=rate(n_pass, total["offered"]),
            decline=total["declined"],
            correct_none=total["correct_none"],
            ineligible_submissions=total["picked_invalid_design"],
            mean_on_qualified={k: rate(total[k], n_pass) for k in physicals[event]},
        )
    elif event == "forecast":
        a = rate(total["correct_pass"], total["true_pass"])
        z = rate(total["correct_fail"], total["true_fail"])
        d.update(
            accuracy=d.pop("exact_best_rate"),
            correct=d.pop("exact_best"),
            passes=total["true_pass"],
            failures=total["true_fail"],
            pass_recall=a,
            failure_recall=z,
            balanced_accuracy=(a + z) * 0.5 if a is not None and z is not None else None,
            brier=total["squared_error"] / n,
        )
    else:
        d.update(
            all_eight=total["perfect"],
            all_eight_rate=total["perfect"] / n,
            possible_all_eight=total["possible"],
            fraction_passed=total["fraction"] / n,
            score=total["game"] / n,
        )
        if event == "repair":
            d.update(
                replacements=total["installed"],
                draft=total["draft"] / n,
                change=total["gain"] / n,
                gained_starts=total["new_passes"],
                lost_starts=total["new_failures"],
                passed_starts_forfeited=total["forfeited_passes"],
            )
    return d


def score(items, answers, *, method=None, view="original"):
    if view not in ORDERS:
        raise ValueError("Unexpected prompt order")
    totals = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for q in items:
        event = q["event"]
        if event == "forecast" and view == "rotated":
            continue
        counts[event] += 1
        group = valid_rows(answers, q, method, view)
        for answer in group:
            for k, v in one(q, answer).items():
                totals[event][k].append(v / len(group))
    result = {}
    for event, values in totals.items():
        t = Counter({k: math.fsum(raw) for k, raw in values.items()})
        result[event] = summarize(event, t, counts[event])
    return result


def identity(q, answer):
    if answer is None:
        return None
    choice = q["choices"][answer[0]]
    return choice["action"]


def stability(items, original, rotated, *, method=None):
    details = defaultdict(Counter)
    for q in items:
        event = q["event"]
        if event == "forecast":
            continue
        left = valid_rows(original, q, method, "original")
        right = valid_rows(rotated, q, method, "rotated")
        size = len(left) * len(right)
        same = same_action = complete = retained = 0
        for a in left:
            for b in right:
                if a is None or b is None:
                    continue
                complete += 1
                same += int(a[0] == b[0])
                same_action += int(identity(q, a) == identity(q, b))
                if event == "repair":
                    retained += int(
                        q["choices"][a[0]]["installed_machine"]
                        == q["choices"][b[0]]["installed_machine"]
                    )
        bucket = details[event]
        bucket["cases"] += 1
        bucket["both_valid"] += complete / size
        bucket["same_option"] += same / size
        bucket["same_action"] += same_action / size
        if event == "repair":
            bucket["same_installed"] += retained / size
    return {k: dict(v, same_action_rate=v["same_action"] / v["cases"]) for k, v in details.items()}


def compare(items, answers, rotated=None, *, method=None):
    out = dict(original=score(items, answers, method=method))
    if rotated is not None:
        out.update(
            rotated=score(items, rotated, method=method, view="rotated"),
            consistency=stability(items, answers, rotated, method=method),
        )
    return out


def evaluate(items, lines, other=None):
    answers, issues = submission(lines, items, "original")
    rotated = None
    notes = {"original": issues}
    if other is not None:
        rotated, notes["rotated"] = submission(other, items, "rotated")
    return dict(issues=notes, **compare(items, answers, rotated))


def load(path, pin=None):
    raw = path.read_bytes()
    if pin is not None and hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Unexpected answer key digest")
    return validate(parse(raw))


def main(folder):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?", type=Path, help="Original answers in JSON Lines format")
    p.add_argument("--rotated", type=Path, help="Second file with answers to the rotated prompts")
    p.add_argument(
        "--control", choices=BASELINES, help="Score this built-in baseline on both orders"
    )
    args = p.parse_args()
    if bool(args.file) == bool(args.control) or (args.control and args.rotated):
        p.error("Choose an answer file or one control")
    data = load(
        folder / "key.json",
        parse((folder.parent.parent / "reports/practice-answers.json").read_bytes())["key_sha256"],
    )
    if args.control:
        out = compare(data, {}, {}, method=args.control)
    else:

        def read(path):
            if path.stat().st_size > 4_194_304:
                p.error("Answer file too large")
            return path.read_bytes().splitlines()

        out = evaluate(data, read(args.file), read(args.rotated) if args.rotated else None)
    print(json.dumps(out, indent=2, allow_nan=False))
