"""Estimate the paired effect of installing a chosen assembly under the same control law."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import bevel_transfer as transfer
import bounded_results as bounded
import numpy as np

from atompile.fetch import atomic_json, digest

paired = bounded.paired
OUT = Path("reports/bevel-transfer.json")


def contrasts(panel, reference, cfg):
    """Use installation-level differences across both arms in the same order."""
    common = paired.difference(panel, reference)
    x, y = (paired.checks(p).all(axis=1) for p in (panel, reference))
    delta = x.astype(int) - y.astype(int)
    result = dict(
        n=len(x),
        selected=int(x.sum()),
        reference=int(y.sum()),
        gained=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        neither=int((~x & ~y).sum()),
        both=int((x & y).sum()),
        change=float(delta.mean()),
        differences=delta.tolist(),
        paired_service=common,
    )
    if cfg is not None:
        result["bootstrap"] = interval(delta, cfg)
    return result


def interval(delta, cfg):
    spec = {k: v for k, v in cfg["bootstrap"].items() if k != "unit"}
    return paired.bootstrap(
        delta, {"testing": {"cases": cfg["panels"]["test"]["cases"], "bootstrap": spec}}
    )


def interaction(feedback, fixed, cfg):
    delta = np.asarray(feedback["differences"]) - np.asarray(fixed["differences"])
    return dict(
        change=float(delta.mean()), differences=delta.tolist(), bootstrap=interval(delta, cfg)
    )


def analyze(ctx, rows):
    cfg, m, _ = ctx
    lines = []
    result = dict(protocol=transfer.PIN, panels={}, resolution={})
    test = {}
    for stage, plan in cfg["panels"].items():
        roles = {name: cfg["roles"][name] for name in plan["roles"]}
        by_control = {}
        for ctrl in plan["controllers"]:
            use = [r for r in rows if r["stage"] == stage and r["controller"] == ctrl]
            groups = paired.by_installation(use, roles, plan["cases"], m[stage]["dt_ps"])
            if sum(2 * len(v) for v in groups.values()) != len(use):
                raise ValueError("Incomplete control panel")
            selected = groups[roles["selected"]]
            by_control[ctrl] = dict(
                scores={k: bounded.profile(groups[i]) for k, i in roles.items()},
                selected_minus={
                    k: contrasts(selected, groups[i], cfg if stage == "test" else None)
                    for k, i in roles.items()
                    if k != "selected"
                },
            )
            for name, i in roles.items():
                panel = groups[i]
                key = (ctrl, name)
                if stage == "test":
                    test[key] = panel
                if stage == "repeat":
                    result["resolution"][ctrl + "_" + name] = paired.replicate(
                        test[key][: len(panel)], panel
                    )
                records = paired.save_lines(stage, i, roles, panel)
                for line, row in zip(records, paired.flat(panel), strict=True):
                    lines.append(
                        dict(
                            controller=ctrl,
                            **line,
                            **row["motor"],
                            **{k: row[k] for k in bounded.EXTRA},
                        )
                    )
        result["panels"][stage] = by_control
    for name in cfg["roles"]:
        if any(
            r["design"] != s["design"] or r["trial"] != s["trial"]
            for r, s in zip(
                paired.flat(test["feedback", name]), paired.flat(test["fixed", name]), strict=True
            )
        ):
            raise ValueError("Different installations across control laws")
    main = result["panels"]["test"]
    fb, constant = (main[name]["selected_minus"]["reference"] for name in ("feedback", "fixed"))
    result["interaction"] = interaction(fb, constant, cfg)
    result["primary"] = {k: v for k, v in fb.items() if k != "paired_service"}
    if not paired.complete(result) or len(lines) != len(rows) or len(rows) != 704:
        raise ValueError("Missing measurements or nonfinite summary")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=lines[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    return result, out.getvalue().encode("utf8")


def result():
    ctx = transfer.settings()
    original = transfer.motor.read()
    newer = transfer.read()
    if original["plan"]["build"] != newer["plan"]["build"]:
        raise ValueError("Use the same solver build across installations")
    primary = transfer.baseline(ctx, original["rows"])
    obj, rows = analyze(ctx, primary + newer["rows"])
    obj.update(
        original=digest(transfer.motor.OUT),
        additional=digest(transfer.OUT),
        sources={
            p.name: digest(p)
            for p in (Path(__file__), Path(bounded.__file__), Path(paired.__file__))
        },
    )
    return obj, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    obj, rows = result()
    dest = OUT.with_suffix(".csv")
    if not a.verify and not dest.exists():
        with dest.open("xb") as f:
            f.write(rows)
    if dest.read_bytes() != rows:
        raise ValueError("Changed comparison table")
    obj["csv"] = digest(dest)
    if not a.verify and not OUT.exists():
        atomic_json(OUT, obj)
    if not paired.play.same(obj, transfer.records.read(OUT)):
        raise ValueError("Changed transfer report")
    print(OUT, digest(OUT))
    print(obj["primary"]["change"], obj["primary"]["bootstrap"]["bounds"])
