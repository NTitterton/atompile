"""Compare self-play to the same number of designer updates with a uniform tester."""

import argparse
import hashlib
import json
import math
from pathlib import Path

REPORTS = Path("reports")
OUTPUT = REPORTS / "tester-effect.json"
SEEDS = [2731503, 2731504, 2731505]
METHODS = ("supervised", "direct", "league")
SOURCES = {
    "shims": "9f2320819650e8ffdd062c0130c80f00c39943482117683beb2c34f1dbd0641a",
    "rebuild": "abceb420690d74817f401694b561a9350cc8f315a04e9fe0337df3399c6cd379",
    "sectors": "1039a9f6f5468f24487b34d0bb4c44c50516b0e50a1166ad74b953b6b39b17a0",
    "edit-ranking": "0ec5a8b13d80bf1efb91040372963571397339c72d121939212eab1106d2c472",
    "whole-pattern": "51ddc3da763766e2cad803352bbf95eaaa03d1230a6ea6af60c701fb6bf87887",
    "tooth-combinations": "157667ebe16ddd87387f9ecd007b68bcabe71f1ae2415647fc9a8768a25123aa",
    "one-tooth-results": "0cf30b8f0ffbcedd970130c17f9711ba36febf9b4af38fba6295f064d4226c7c",
}


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed input {path}")
    return json.loads(raw)


def schedule(run):
    """Check recorded training lengths, including example order when recorded."""
    if run["parameters"] != 331776 or sorted(run["seeds"]) != list(map(str, SEEDS)):
        raise ValueError("Unmatched seeds or parameter counts")
    counts = []
    for seed in SEEDS:
        entry = run["seeds"][str(seed)]
        if entry["seed"] != seed or set(entry["history"]) != set(METHODS):
            raise ValueError("Missing training branch")
        records = {}
        for method in METHODS:
            steps = entry["history"][method]
            epochs = 4 if method == "supervised" else 6
            if [x["epoch"] for x in steps] != list(range(1, epochs + 1)):
                raise ValueError("Different number of training passes")
            records[method] = [
                (x["updates"], x["examples"], x["tokens"], x.get("order")) for x in steps
            ]
        if records["direct"] != records["league"]:
            raise ValueError("Designer training budgets differ")
        counts.append(
            {
                name: dict(
                    updates=sum(x[0] for x in steps),
                    examples=sum(x[1] for x in steps),
                    tokens=sum(x[2] for x in steps),
                    order_recorded=all(x[3] is not None for x in steps),
                )
                for name, steps in records.items()
            }
        )
    if counts[1:] != counts[:1] * 2:
        raise ValueError("Different training budgets across seeds")
    return counts[0]


def margins(measurements, higher):
    """Positive always favors self-play. Pair before taking the mean."""
    if set(measurements) != set(METHODS) or any(
        len(v) != len(SEEDS) or not all(math.isfinite(x) for x in v) for v in measurements.values()
    ):
        raise ValueError("Missing paired measurements")
    wins = {}
    for k in ("direct", "supervised"):
        values = [
            (a - b) if higher else (b - a)
            for a, b in zip(measurements["league"], measurements[k], strict=True)
        ]
        wins[k] = dict(
            per_seed=values,
            mean=math.fsum(values) / len(values),
            better=sum(x > 0 for x in values),
            tied=values.count(0),
            worse=sum(x < 0 for x in values),
        )
    return wins


def launches(report, study):
    if study == "shims":
        panel = report["panels"]["test"]
        return panel["rows"], panel["results"], "by_seed"
    if study == "rebuild":
        panel = report["panels"]["test"]
        return panel["sites"], panel["policies"], "per_seed_score"
    panel = report["panels"]["main.2000"]
    if panel["rotated"] or panel["criteria_ppm"] != 2000:
        raise ValueError("Expected original sector grading")
    return report["count"], panel["results"], "scores"


def decisions(report, study, mode):
    if study in ("shims", "rebuild", "sectors", "edit-ranking"):
        n, results, field = launches(report, study)
        entries = {k: results[mode + "." + k if mode else k] for k in METHODS}
        values = {k: t[field] for k, t in entries.items()}
        for k, record in entries.items():
            if not math.isclose(math.fsum(values[k]) / 3, record["score"], rel_tol=1e-12):
                raise ValueError("Unmatched game score")
        return n, values, True
    if study == "whole-pattern":
        results = report["metrics"]["players"]
    elif study == "tooth-combinations":
        results = report["metrics"]["policies"]
    else:
        results = report["results"]["methods"]
    values = {}
    counts = set()
    for k in METHODS:
        name = mode + "/" + k if mode else k
        entries = [results[f"{name}-{seed}"] for seed in SEEDS]
        counts.update(x["questions" if study == "one-tooth" else "submissions"] for x in entries)
        values[k] = [x["worst"] for x in entries]
        if name in results and not math.isclose(
            math.fsum(values[k]) / 3, results[name]["worst"], rel_tol=1e-12
        ):
            raise ValueError("Unmatched torque cost")
    if counts != {480}:
        raise ValueError("Incomplete stationary panel")
    return 480, values, False


def fits(report, study):
    single = {
        "shims": "shims",
        "sectors": "sector",
        "rebuild": "rebuild",
        "edit-ranking": "ranking",
        "whole-pattern": "pattern",
    }
    if study in single:
        name = single[study] + "-fit"
        fit = read(REPORTS / (name + ".json"), report["fit"])
        if study == "edit-ranking":
            for mode in ("plain", "ranked"):
                yield mode, name, report["fit"], fit["views"][mode]["run"]
        else:
            yield "", name, report["fit"], fit["run"]
    else:
        combo = study == "tooth-combinations"
        prefix = "combination" if combo else "one-tooth"
        for mode in ("physical", "ranked") if combo else ("plain", "guided"):
            name = prefix + "-fit-" + mode
            pin = report["models"][mode]
            fit = read(REPORTS / (name + ".json"), pin)
            if fit["order" if combo else "mode"] != mode:
                raise ValueError("Different input encoding")
            yield mode, name, pin, fit["run"]


def summarize():
    rows = []
    for name, pin in SOURCES.items():
        report = read(REPORTS / (name + ".json"), pin)
        study = name.removesuffix("-results")
        spec = report["spec" if study == "whole-pattern" else "protocol"]
        read(Path("configs") / (study + ".json"), spec)
        for mode, fit, digest, run in fits(report, study):
            if run["study" if study == "tooth-combinations" else "protocol"] != spec:
                raise ValueError("Training and evaluation protocols differ")
            n, values, higher = decisions(report, study, mode)
            rows.append(
                dict(
                    study=study,
                    view=mode or None,
                    score_report=name,
                    fit_report=fit,
                    fit_sha256=digest,
                    protocol=spec,
                    budget_per_seed=schedule(run),
                    requests=n,
                    metric="game" if higher else "worst_squared_torque_error",
                    higher_is_better=higher,
                    values=values,
                    means={k: math.fsum(v) / len(v) for k, v in values.items()},
                    self_play_advantage=margins(values, higher),
                )
            )
    return dict(version="tester-effect-1", sources=SOURCES, seeds=SEEDS, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="Save to a fresh output file instead of verifying"
    )
    args = parser.parse_args()
    report = summarize()
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.write:
        with args.write.open("xb") as f:
            f.write(raw)
    elif OUTPUT.read_bytes() != raw:
        parser.error("The recorded comparisons differ")
    for row in report["rows"]:
        d = row["self_play_advantage"]["direct"]
        print(row["study"], row["view"] or "", row["requests"], d["mean"], d["per_seed"])


if __name__ == "__main__":
    main()
