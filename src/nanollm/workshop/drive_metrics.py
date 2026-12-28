"""Replay two-drive objectives and score locked choices in four-installation groups."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import game

from . import drive_selection as data
from . import two_drives as study


def read(path):
    return json.loads(Path(path).read_bytes())


def vectors(doc, menus):
    """Validate every option before comparing preferences, including losing scores."""
    if set(doc) != set(data.POLICIES):
        raise ValueError("Incomplete policy list")
    for rows in doc.values():
        if len(rows) != len(menus) or any(
            not isinstance(z, list)
            or len(z) != len(menu.codes)
            or any(type(s) not in (int, float) or not math.isfinite(s) for s in z)
            for z, menu in zip(rows, menus, strict=True)
        ):
            raise ValueError("Invalid logits")
    return doc


def log_policy(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite action scores")
    z = x - x.max()
    return z - np.log(np.exp(z).sum())


def trace_replay(menus, scores, trace, history):
    """Replay the scalar losses and the tester independently on CPU, without gradients."""
    from . import drive_fit

    cfg = data.settings()["fit"]
    policies = set(data.POLICIES[1:])
    if set(trace) != policies or set(history) != policies:
        raise ValueError("Missing optimization run")
    checks = {}
    for k in data.POLICIES[1:]:
        sft = k == "supervised"
        controls = scores["base" if sft else "supervised"]
        n = cfg["supervised_epochs" if sft else "game_epochs"]
        if len(history[k]) != n or len(trace[k]) != n:
            raise ValueError("Incomplete training history")
        testers = [np.zeros(len(m.sites)) for m in menus]
        max_error = 0.0
        for epoch, (result, entries) in enumerate(zip(history[k], trace[k], strict=True)):
            batches = drive_fit.batches(menus, epoch, supervised=sft)
            order = [i for batch in batches for i in batch]
            if (
                [i for i, _ in entries] != order
                or result["epoch"] != epoch + 1
                or result["updates"] != len(batches)
                or result["menus"] != len(entries)
                or not entries
                or not math.isfinite(result["mean_norm"])
                or result["mean_norm"] <= 0
            ):
                raise ValueError("Different minibatches, epochs or gradient history")
            costs, payoffs, divergences = [], [], []
            pairs = 0
            for j, (i, logits) in enumerate(entries):
                if epoch == 0 and j < len(batches[0]) and logits != controls[i]:
                    raise ValueError("Changed starting policy")
                if len(logits) != len(menus[i].codes):
                    raise ValueError("Different options in training trace")
                table = np.asarray(menus[i].units, dtype=float) / 16
                lp = log_policy(logits)
                if sft:
                    mean = table.mean(1)
                    costs.append(-lp[mean == mean.max()].mean())
                else:
                    q = np.exp(log_policy(testers[i]))
                    p = np.exp(lp)
                    by_site = p @ table
                    payoff = by_site @ q
                    kl = p @ (lp - log_policy(controls[i]))
                    payoffs.append(payoff)
                    divergences.append(kl)
                    costs.append(-payoff + cfg["kl"] * kl)
                    pairs += table.size
                    if k == "league":
                        testers[i] -= cfg["tester_rate"] * by_site
            if result["cells"] != pairs:
                raise ValueError("Changed number of action pairs")
            for name, values in (("loss", costs), ("reward", payoffs), ("kl", divergences)):
                if values:
                    error = abs(float(np.mean(values)) - result[name])
                    if not math.isfinite(error) or error > 2e-5:
                        raise ValueError("Failed to recover objective or tester")
                    max_error = max(error, max_error)
        checks[k] = dict(
            updates=sum(r["updates"] for r in history[k]),
            seen=sum(r["menus"] for r in history[k]),
            tokens=sum(r["tokens"] for r in history[k]),
            pairs=sum(r["cells"] for r in history[k]),
            max_mean_error=max_error,
            tester_mean_peak=float(np.mean([np.exp(log_policy(v)).max() for v in testers])),
        )
    return checks


def training_summary(menus, scores):
    groups = [np.asarray(m.units, dtype=float) / 16 for m in menus]
    stats = {}
    for k in data.POLICIES:
        ids = [int(np.argmax(z)) for z in scores[k]]
        achieved = [v[i] for i, v in zip(ids, groups, strict=True)]
        stats[k] = dict(
            mean=float(np.mean([s.mean() for s in achieved])),
            mean_worst=float(np.mean([s.min() for s in achieved])),
            at_best=sum(
                int(x.mean() == q.mean(1).max()) for x, q in zip(achieved, groups, strict=True)
            ),
            changed_from_supervision=sum(
                int(i != np.argmax(z)) for i, z in zip(ids, scores["supervised"], strict=True)
            ),
        )
    return dict(
        menus=len(menus),
        options=sum(len(m.codes) for m in menus),
        distinct_installations=len({site for m in menus for site in m.sites}),
        cells=sum(t.size for t in groups),
        informative=sum(int(np.ptp(t.mean(1)) > 0) for t in groups),
        maximum=float(np.mean([x.mean(1).max() for x in groups])),
        policies=stats,
    )


def fit_report(root):
    from . import drive_fit

    doc = drive_fit.verify_run(root, "fit")
    menus = data.restore(root, "fit")[0]
    scores = vectors(read(root / "fit-scores.json"), menus)
    control = trace_replay(menus, scores, read(root / "training-trace.json"), doc["history"])
    return dict(run=doc, checks=control, training=training_summary(menus, scores))


def decisions(menus, scores, full):
    vectors(scores, menus)
    vectors(full, menus)
    plan = {}
    for k in data.POLICIES:
        a = np.asarray(scores[k])
        b = np.asarray(full[k])
        primary = a.argmax(1)
        dense = b.argmax(1)
        plan[k] = dict(
            suffix=primary.tolist(),
            full=dense.tolist(),
            changes=int((primary != dense).sum()),
            max_abs=float(np.abs(a - b).max()),
            counts=np.bincount(primary, minlength=a.shape[1]).tolist(),
        )
    return plan


def commit(root, selection):
    from . import drive_fit

    doc = drive_fit.verify_run(root, "predict")
    compare_lock(read(data.TRAIN), fit_report(root))
    menus, choices = data.deployment(selection)
    data.materialize(root, menus, deployment=choices, verify=True)
    scores = read(root / "predict-scores.json")
    full = read(root / "predict-full.json")
    order = decisions(menus, scores, full)
    return dict(
        protocol=data.PIN,
        selection=selection,
        training=digest(data.TRAIN),
        run=doc,
        deployment=choices,
        options=list(menus[0].codes),
        scores=scores,
        full_scores=full,
        choices=order,
    )


def locked(selection, answers):
    if not answers or digest(data.SEAL) != answers:
        raise ValueError("Commit all deployment choices before measuring their outcomes")
    doc = read(data.SEAL)
    menus, choices = data.deployment(selection)
    if (
        doc["protocol"] != data.PIN
        or doc["selection"] != selection
        or doc["training"] != digest(data.TRAIN)
        or doc["deployment"] != choices
        or doc["options"] != list(menus[0].codes)
        or doc["run"]["adapters"] != read(data.TRAIN)["run"]["adapters"]
        or doc["choices"] != decisions(menus, doc["scores"], doc["full_scores"])
    ):
        raise ValueError("Different selector, menu or assignment")
    return doc, menus


def panels(source, sha256, selection):
    """Use checked public test panels or reconstruct just these rows from the simulations."""
    if source is not None:
        from atompile import guide

        known = guide.read()["editions"].get("two-drives", {})
        pin = sha256 or known.get("manifest")
        if not pin:
            raise ValueError("Specify the verified Two Drives manifest SHA-256")
        db = Snapshot(source, sha256=pin)
        for batch in db.batches("panels", "test"):
            yield from batch.to_pylist()
    else:
        from . import two_archive

        class Summary(two_archive.Tables):
            def add(self, name, row):
                if name == "panels":
                    super().add(name, row)

        recorded = Summary()
        for stage in study.PANELS:
            study.evaluate(study.ROOT, stage, selection, emit=recorded)
        yield from recorded.table("panels", "test").to_pylist()


def observations(records, doc, menus):
    sites = [site for m in menus for site in m.sites]
    codes = menus[0].codes
    roles = doc["deployment"]["machines"]
    spec = study.settings()["analysis"]["panels"]
    aligned = {}
    for row in records:
        stage = row["stage"]
        j = int(row["id"].split(".")[-1])
        if stage not in spec or not 0 <= j < spec[stage][0] or row["id"] != f"{stage}.{j:04}":
            raise ValueError("Unknown test installation")
        if tuple(game.Installation(**row["installation"]).vector) != sites[j]:
            raise ValueError("Wrong site in deployment panel")
        build = data.choices.compact({k: row["build"][k] for k in data.choices.FIELDS})
        names = set(roles).intersection(row["labels"])
        if names != {k for k, v in roles.items() if v == build}:
            raise ValueError("Mismatched hardware or role")
        if not names:
            continue
        key = stage, j, codes.index(build)
        p, q = row["speed_passed"], row["torque_passed"]
        if (
            key in aligned
            or any(type(n) is not int or n not in range(5) for n in (p, q))
            or row["passed"] != p + q
            or row["score"] != (p + q + 8 * (p + q == 8)) / 16
        ):
            raise ValueError("Duplicate or invalid outcome")
        aligned[key] = (p, q)
    out = {}
    for stage in study.PANELS:
        size = spec[stage][0]
        if size % 4 or any(
            (stage, i, j) not in aligned for i in range(size) for j in range(len(codes))
        ):
            raise ValueError("Missing installation or candidate")
        out[stage] = np.asarray(
            [[aligned[stage, i, j] for j in range(len(codes))] for i in range(size)], int
        ).reshape(-1, 4, len(codes), 2)
    return out


def difference(a, b, samples):
    d = a - b
    return dict(
        delta=float(d.mean()),
        better=int((d > 0).sum()),
        tied=int((d == 0).sum()),
        worse=int((d < 0).sum()),
        interval=np.percentile(d[samples].mean(1), data.settings()["test"]["percentiles"]).tolist(),
    )


def panel_report(stage, passed, doc):
    # Axis order is request, installation, machine, drive.
    n, m, k, d = passed.shape
    if (m, d) != (4, 2) or k != len(doc["options"]) or np.any((passed < 0) | (passed > 4)):
        raise ValueError("Expected a complete 4 x options x 2 table per request")
    totals = passed.sum(3)
    grade = (totals + 8 * (totals == 8)) / 16
    mean = grade.mean(1)
    cfg = data.settings()["test"]
    rng = np.random.default_rng([cfg["seed"], study.PANELS.index(stage)])
    resamples = rng.integers(0, n, (cfg["draws"], n))
    handling = doc["deployment"]
    fixed = doc["options"].index(handling["machines"][handling["fixed"]])
    policies = {name: v["suffix"][:n] for name, v in doc["choices"].items()}
    policies.update(fixed=[fixed] * n, oracle=mean.argmax(1).tolist())
    panels = {}
    points = {}
    uniform = mean.mean(1)
    for name, ids in policies.items():
        side = np.arange(n)
        by_site = grade[side, :, ids]
        points[name] = mean[side, ids]
        successes = passed[side, :, ids, :]
        expected = float(mean[:, ids].mean())
        # The same choice histogram evaluated against every request.
        panels[name] = dict(
            mean=float(points[name].mean()),
            mean_worst=float(by_site.min(1).mean()),
            complete=int((successes.sum(2) == 8).sum()),
            speed_passes=int(successes[:, :, 0].sum()),
            torque_passes=int(successes[:, :, 1].sum()),
            reassigned=expected,
            assignment_advantage=float(points[name].mean() - expected),
            counts=np.bincount(ids, minlength=k).tolist(),
        )
    points["uniform"] = uniform
    panels["uniform"] = dict(
        mean=float(grade.mean()),
        mean_worst=float(grade.min(1).mean()),
        complete=float((totals == 8).sum() / k),
        speed_passes=float(passed[..., 0].sum() / k),
        torque_passes=float(passed[..., 1].sum() / k),
    )
    for i, code in enumerate(doc["options"]):
        panels.setdefault("hardware", []).append(
            dict(
                index=i,
                roles=[role for role, b in handling["machines"].items() if b == code],
                mean=float(mean[:, i].mean()),
                complete=int((totals[:, :, i] == 8).sum()),
            )
        )
    variants = {}
    for name, report in doc["choices"].items():
        alt = report["full"][:n]
        variants[name] = dict(
            changes=sum(i != j for i, j in zip(alt, policies[name], strict=True)),
            mean=float(mean[np.arange(n), alt].mean()),
        )
    diffs = {
        k: difference(points["league"], v, resamples) for k, v in points.items() if k != "league"
    }
    return dict(
        requests=n,
        installations=4 * n,
        policies=panels,
        league_minus=diffs,
        full_block=variants,
        selected_scores={k: v.tolist() for k, v in points.items()},
    )


def evaluate(selection, answers, *, source=None, sha256=None):
    doc, menus = locked(selection, answers)
    trials = observations(panels(source, sha256, selection), doc, menus)
    return dict(
        protocol=data.PIN,
        selection=selection,
        choices=answers,
        panels={k: panel_report(k, v, doc) for k, v in trials.items()},
    )
