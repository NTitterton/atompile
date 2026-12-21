"""Choose both peak-contact windows before flexible tests of the two policy searches."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.synthesis.space import Domain

from . import duty_trials as study

PLAN = Path("configs/segment-policy.json")
ROOT = Path("runs/policy-windows")
CENTERS = {"policy-model": "model-full", "policy-uniform": "uniform-full"}
METRIC = "peak_mean_0p1ps_contact_nn"


def start_time(step, cutoff):
    return max(0, min((round(step / 100) - 3) * 100, cutoff - 600)) / 100


def choose(traces):
    if set(traces) != set(CENTERS.values()):
        raise ValueError("Expected both operating histories")
    cutoff = min(len(t) for t in traces.values()) - 1
    if cutoff < 600:
        raise ValueError("Too little joint travel for a six-ps segment")
    peaks = {}
    for name, trace in traces.items():
        if (
            trace.shape != (len(trace), 10)
            or not np.all(np.isfinite(trace))
            or not np.allclose(trace[:, 0], np.arange(len(trace)) * 0.01, rtol=0, atol=1e-9)
            or (trace[:, 9] < 0).any()
        ):
            raise ValueError("Invalid rigid control")
        j = int(np.argmax(trace[: cutoff + 1, 9]))
        peaks[name] = dict(step=j, force_nn=float(trace[j, 9]), start_ps=start_time(j, cutoff))
    return cutoff, peaks


def settings():
    p = study.read(PLAN)
    cfg = study.settings()
    if (
        p["version"] != "policy-impact-v1"
        or p["windows"] != CENTERS
        or p["opening"] != "open-interface"
        or p["duration_ps"] != 6
        or p["primary"] != METRIC
        or p["comparison"] != str(study.PLAN)
        or p["searches"] != cfg["primary"]
        or p["pairs"] != list(CENTERS.values())
        or p["pairs"] != [cfg["programs"][name]["folder"] for name in cfg["primary"]]
        or len(p["plans"]) != 2
        or len({r["seed"] for r in p["plans"]}) != 2
        or any((r["dt_fs"], r["kelvin"], r["heat_ps"]) != (0.1, 300, 1) for r in p["plans"])
    ):
        raise ValueError("Changed policy windows")
    return p, cfg


def build(folder=study.PORTABLE, root=ROOT):
    p, cfg = settings()
    traces = {}
    sources = {}
    domain = Domain()
    for arm, name in zip(p["searches"], p["pairs"], strict=True):
        _, _, record = study.source(cfg, arm, domain, folder)
        target = folder / name / "motion.npy"
        sources[name] = dict(**record, trace=digest(target))
        traces[name] = np.load(target, allow_pickle=False, mmap_mode="r")
    cutoff, peaks = choose(traces)
    for key, name in CENTERS.items():
        spec = dict(
            study=key,
            protocol=p,
            comparison_sha256=digest(study.PLAN),
            inputs=sources,
            peaks=peaks,
            last_common_step=cutoff,
            start_ps=peaks[name]["start_ps"],
            plans=p["plans"],
            pairs=p["pairs"],
            code=digest(Path(__file__)),
        )
        study.lock(root / key / "selected.json", spec, False)
    return peaks


def validate(conf, designs):
    p, cfg = settings()
    owner = CENTERS[conf["study"]]
    peak = conf["peaks"][owner]
    start = conf["start_ps"]
    j = peak["step"]
    cutoff = conf["last_common_step"]
    if (
        conf["protocol"] != p
        or conf["pairs"] != p["pairs"]
        or conf["plans"] != p["plans"]
        or conf["comparison_sha256"] != digest(study.PLAN)
        or conf["code"] != digest(Path(__file__))
        or set(designs) != set(p["pairs"])
        or peak["start_ps"] != start
        or not 0 <= j <= cutoff
        or cutoff < 600
        or start != start_time(j, cutoff)
        or not math.isclose(
            designs[owner]["rigid"]["peak_net_contact_nn"], peak["force_nn"], abs_tol=1e-9
        )
        or not math.isclose(designs[owner]["rigid"]["peak_net_contact_ps"], j / 100, abs_tol=1e-9)
    ):
        raise ValueError("Unmatched peak-contact comparison")
    for arm, name in zip(cfg["primary"], p["pairs"], strict=True):
        d = designs[name]
        src = conf["inputs"][name]
        if (
            d["rigid_motion_sha256"] != src["trace"]
            or d["pair_sha256"] != src["pair_sha256"]
            or d["relaxation"]["recipe"]["start_ps"] != start
            or (src["adapter"] is None) != (arm == "uniform_search")
        ):
            raise ValueError("Wrong policy design or time")


def summarize(tables):
    from atompile.mobile import validate as check_table

    by_window = {}
    reference = None
    metrics = (
        "peak_net_contact_nn",
        METRIC,
        "mean_contact_nn",
        "output_travel_deg",
        "max_relative_phase_teeth",
    )
    p, _ = settings()
    names = p["pairs"]
    trials = [r["name"] for r in p["plans"]]
    for key in CENTERS:
        path = tables / ("mobile-" + key) / "manifest.json"
        info = study.read(path)
        check_table(info)
        conf = info["source"]
        inputs = (conf["inputs"], conf["peaks"], conf["last_common_step"])
        if conf["study"] != key or (reference is not None and reference != inputs):
            raise ValueError("Different source motion")
        reference = inputs

        def extract(name, designs=info["designs"]):
            results = designs[name]
            return {
                plan: {k: v[k] for k in metrics}
                for plan, v in [
                    ("rigid", results["rigid"]),
                    *((s, results["trials"][s]["driven"]) for s in trials),
                ]
            }

        measures = {n: extract(n) for n in names}
        left, right = names
        differences = {
            plan: {
                metric: measures[left][plan][metric] - measures[right][plan][metric]
                for metric in metrics
            }
            for plan in ("rigid", *trials)
        }
        if differences != info["contrast"]["left_minus_right"]:
            raise ValueError("Different paired statistics")
        by_window[key] = dict(
            start_ps=conf["start_ps"], manifest=digest(path), metrics=measures, delta=differences
        )

    def avg(values):
        return float(np.mean(values))

    mean = {
        n: avg([w["metrics"][n][s][METRIC] for w in by_window.values() for s in trials])
        for n in names
    }
    differences = [w["delta"][s][METRIC] for w in by_window.values() for s in trials]
    return dict(
        protocol=p,
        sources=reference[0],
        peaks=reference[1],
        last_common_step=reference[2],
        windows=by_window,
        distinct_starts=len({v["start_ps"] for v in by_window.values()}),
        primary_means_nn=mean,
        primary_differences_nn=differences,
        average_change_nn=avg(differences),
        repeats="Two seeds on the same pair of designs and two selected rigid peaks",
    )


def report(tables=Path("artifacts/atompile"), path=Path("reports/flexible-policy.json")):
    result = summarize(tables)
    atomic_json(path, result)
    return result
