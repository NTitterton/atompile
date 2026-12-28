"""Compare committed choices on whole groups of four without a model or simulator."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from . import drive_choices, guide, resources, tables
from .snapshot import Snapshot

CHOICES = resources.SNAPSHOTS.with_name("drive-selector-choices.json")
PIN = "21701121811496841ebec9a675505b0604e43ebcc9fa7d947c7b6318c9f564a8"
MODELS = ("base", "supervised", "direct", "league")
POLICIES = (*MODELS, "fixed", "uniform", "oracle")
ROLES = ("new", "catalog", "mount", "model", "known", "opening")
SIZES = {"test": 192, "refine": 24, "endurance": 32}
SEED = 2731492
DRAWS = 8192


def load():
    """Recover the committed actions from the logits, with a deterministic tie break."""
    source = CHOICES.read_bytes()
    if hashlib.sha256(source).hexdigest() != PIN:
        raise ValueError("Different drive selector deployment")
    doc = json.loads(source)
    plan, options = doc["deployment"], doc["options"]
    machines, validation = plan["machines"], plan["validation"]
    if (
        set(machines) != set(ROLES)
        or set(validation) != set(ROLES)
        or plan["fixed"] != max(ROLES, key=validation.__getitem__)
        or not 2 <= len(options) <= 6
        or options != drive_choices.ordered(set(machines.values()))
        or set(doc["choices"]) != set(MODELS)
    ):
        raise ValueError("Different finalists or validation winner")
    for model in MODELS:
        for key, output in (("scores", "suffix"), ("full_scores", "full")):
            scores = doc[key][model]
            if len(scores) != 48:
                raise ValueError("Expected 48 deployment groups")
            actions = []
            for row in scores:
                if len(row) != len(options) or any(
                    type(x) not in (int, float) or not math.isfinite(x) for x in row
                ):
                    raise ValueError("Invalid selector logit")
                actions.append(row.index(max(row)))
            if actions != doc["choices"][model][output]:
                raise ValueError("Different choice from the saved logits")
    return doc


def assignment(doc, policy, group):
    """Return the selected physical machine, including all its possible names."""
    if policy not in (*MODELS, "fixed") or type(group) is not int or not 0 <= group < 48:
        raise ValueError("Expected a committed policy and group 0 to 47")
    plan = doc["deployment"]
    machines = plan["machines"]
    if policy == "fixed":
        index = doc["options"].index(machines[plan["fixed"]])
    else:
        index = doc["choices"][policy]["suffix"][group]
    code = doc["options"][index]
    return dict(
        policy=policy,
        group=group,
        action=index,
        machine=json.loads(code),
        roles=[k for k in ROLES if machines[k] == code],
        choices=PIN,
    )


def observations(db, panel, doc):
    """Check the machine aliases, site alignment and all eight starts per cell."""
    machines = doc["deployment"]["machines"]
    size = SIZES[panel]
    options = doc["options"]
    # Each physical machine has one row per installation even when it won several searches.
    labels = [{k for k in ROLES if machines[k] == code} for code in options]
    sites = {}
    results = np.full((len(options), size, 2), -1, dtype=int)
    ids = {f"{panel}.{i:04}": i for i in range(size)}
    for batch in db.batches("panels", "test"):
        for row in batch.to_pylist():
            if row["stage"] != panel:
                continue
            if row["id"] not in ids:
                raise ValueError("Unexpected installation")
            j = ids[row["id"]]
            if sites.setdefault(j, row["installation"]) != row["installation"]:
                raise ValueError("Different conditions for the same installation")
            code = drive_choices.compact({k: row["build"][k] for k in drive_choices.FIELDS})
            found = set(row["labels"]) & set(ROLES)
            if code not in options and not found:
                continue
            if code not in options or labels[options.index(code)] != found:
                raise ValueError("Changed hardware or validation labels")
            i = options.index(code)
            a, b = row["speed_passed"], row["torque_passed"]
            if (
                results[i, j, 0] != -1
                or any(type(x) is not int or not 0 <= x <= 4 for x in (a, b))
                or a + b != row["passed"]
                or row["score"] != (1 if a + b == 8 else (a + b) / 16)
            ):
                raise ValueError("Inconsistent or repeated machine measurement")
            results[i, j] = a, b
    if (results < 0).any():
        raise ValueError("Missing selector comparison")
    return results.reshape(len(options), size // 4, 4, 2)


def compare(doc, passed, panel, left, right):
    """Test a fixed choice per group. The uniform policy integrates over actions."""
    if left == right or any(k not in POLICIES for k in (left, right)):
        raise ValueError("Choose two distinct policies from " + ", ".join(POLICIES))
    k, n, sites, drives = passed.shape
    if (k, 4 * n, sites, drives) != (len(doc["options"]), SIZES[panel], 4, 2):
        raise ValueError("Expected four installations per request and two drive tests")
    totals = passed.sum(axis=-1)
    grades = np.where(totals == 8, 1.0, totals / 16)
    means = grades.mean(2)
    outcomes = {}
    per_group = {}
    for policy in (left, right):
        if policy == "oracle":
            ids = means.argmax(axis=0)
        elif policy == "uniform":
            ids = None
        else:
            ids = np.array([assignment(doc, policy, g)["action"] for g in range(n)])
        if ids is None:
            weights = np.full((k, n), 1 / k)
        else:
            weights = np.zeros((k, n))
            weights[ids, np.arange(n)] = 1
        group = means.mean(0) if ids is None else (means * weights).sum(0)
        per_group[policy] = group
        reassigned = float(group.mean()) if ids is None else float(weights.mean(1) @ means.mean(1))
        counts = weights.sum(1)

        def count(values, weights=weights, expected=ids is None):
            x = float((values * weights).sum())
            return x if expected else int(x)

        outcomes[policy] = dict(
            mean=float(group.mean()),
            mean_worst=float((grades.min(2) * weights).sum() / n),
            complete=count((totals == 8).sum(2)),
            speed_passes=count(passed[..., 0].sum(2)),
            torque_passes=count(passed[..., 1].sum(2)),
            reassigned=reassigned,
            assignment_advantage=float(group.mean() - reassigned),
            counts=counts.tolist() if ids is None else counts.astype(int).tolist(),
            actions=None if ids is None else ids.tolist(),
            scores=group.tolist(),
        )
    diff = per_group[left] - per_group[right]
    rng = np.random.default_rng([SEED, list(SIZES).index(panel)])
    resampled = diff[rng.integers(n, size=(DRAWS, n))].mean(axis=1)
    return dict(
        edition="two-drives",
        panel=panel,
        requests=n,
        installations=4 * n,
        choices=PIN,
        options=list(map(json.loads, doc["options"])),
        roles={
            key: doc["options"].index(code) for key, code in doc["deployment"]["machines"].items()
        },
        left=left,
        right=right,
        policies=outcomes,
        primary=(panel, left, right) == ("test", "league", "supervised"),
        seed=SEED,
        draws=DRAWS,
        difference=dict(
            delta=float(diff.mean()),
            interval=np.percentile(resampled, [5, 95]).tolist(),
            better=int((diff > 0).sum()),
            tied=int((diff == 0).sum()),
            worse=int((diff < 0).sum()),
        ),
    )


def show(result):
    n = result["installations"]
    print(f"Two Drives / {result['panel']}    {n} installations in {n // 4} groups of four")
    print(
        f"{'':23} {'Mean':>9}  {'Worst¹':>9}  {'All 8':>8}  {'Speed':>8}  {'Torque':>8}  {'Reassigned':>11}"
    )
    for name, v in result["policies"].items():
        print(
            f"{name:23} {v['mean']:9.5f}  {v['mean_worst']:9.5f}  {v['complete']:8.2f}  {v['speed_passes']:8.2f}  {v['torque_passes']:8.2f}  {v['reassigned']:11.5f}"
        )
    print(f"¹ Mean of the lowest score in each group. All 8 out of {n}, each drive out of {n * 4}.")
    print("Reassigned gives the expected mean after moving the same choices between groups.")
    if "uniform" in result["policies"]:
        print("Uniform averages over all options. Its counts are expectations.")
    if "oracle" in result["policies"]:
        print("The oracle sees the results before choosing.")
    d = result["difference"]
    low, high = d["interval"]
    print(
        f"{result['left']} minus {result['right']}   {d['delta']:+.5f}   paired 90% interval [{low:+.5f}, {high:+.5f}]"
    )
    print(f"Groups   {d['better']} better    {d['tied']} tied    {d['worse']} worse")


def run(args):
    name = "two-drives"
    if args.edition != name or args.panel not in SIZES:
        raise ValueError("Use --selector with two-drives on test, refine or endurance")
    left, right = args.left or "league", args.right or "supervised"
    if left == right or any(k not in POLICIES for k in (left, right)):
        raise ValueError("Choose two distinct policies from " + ", ".join(POLICIES))
    doc = load()
    if args.download:
        tables.obtain(name, tables=[("panels", "test")], out=args.root, limit_mb=args.limit_mb)
    root = args.root / name
    if not (root / "manifest.json").is_file():
        raise ValueError(f"Missing {root}. Use --download to fetch the public panels")
    db = Snapshot(root, sha256=guide.read()["editions"][name]["manifest"])
    result = compare(doc, observations(db, args.panel, doc), args.panel, left, right)
    result.update(manifest=db.sha256, tables=["panels"], split="test")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        show(result)
