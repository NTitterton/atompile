"""Build an offline atom inspector for any exported pair or matched set of designs."""

from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from atompile.fetch import digest
from atompile.resources import MOORE_NOTICE

from . import panel
from .player import compact, samples, sites

HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_bytes())


def closest(pair, pose, multiplier):
    """Reconstruct the pair with the smallest r/sigma from coordinates at one frame."""
    driver, follower = pair.place(pose)
    best = (float("inf"),)
    for a, b, sigma in ((6, 6, 3.4), (6, 1, 3.025), (1, 6, 3.025), (1, 1, 2.65)):
        ix = np.flatnonzero(driver.numbers == a)
        jx = np.flatnonzero(follower.numbers == b)
        if not len(ix) or not len(jx):
            continue
        dist, ix1 = cKDTree(driver.xyz[ix]).query(follower.xyz[jx])
        j = int(dist.argmin())
        i = int(ix[ix1[j]])
        d = float(dist[j])
        best = min(best, (d / (sigma * multiplier), i, int(jx[j]), d))
    reduced, i, j, dist = best
    return dict(
        ids=[i + 1, len(driver) + j + 1],
        center=((driver.xyz[i] + follower.xyz[j]) * 0.5).tolist(),
        distance=dist,
        reduced=reduced,
    )


def panel_summary(root, report):
    if (report["source"] or {}).get("study") == "installed-pair-v1":
        from . import installed, transfer

        src = report["source"]
        _, spec = installed.request(src["request"])
        trials = read(root / "trials.json")["cycles"]
        settings = {
            name: (dict(case, dt_ps=dt) if name == "half_step" else case)
            for name, case, dt in transfer.conditions(read(installed.PLAN), spec, 0)
        }
        return summary_of(trials, settings, src["trials_sha256"])
    folder = root / "panel"
    if not (folder / "results.json").is_file():
        return None
    summary = read(folder / "results.json")
    recipe = read(folder / "recipe.json")
    data = summary["trials"]
    if (
        recipe["program"] != digest(root / "pair.json")
        or digest(folder / "recipe.json") != summary["recipe"]
        or recipe["inputs"].keys() != data.keys()
        or report["operation"]["max_dt_ps"] == recipe["step"]
        and recipe["cycle"] == report["operation"]["pitches"]
        and data["nominal"] != report["simulation"]
    ):
        raise ValueError("Inconsistent panel")
    for name, case in recipe["inputs"].items():
        if not name.replace("_", "").isalpha():
            raise ValueError("Unsafe condition name")
        row = read(folder / (name + ".json"))
        if row != dict(recipe=summary["recipe"], name=name, case=case, result=data[name]):
            raise ValueError("Invalid trial or settings")
    return summary_of(data, recipe["inputs"], digest(folder / "results.json"))


def summary_of(data, settings, sha):
    cases = {}
    for name in settings:
        item = data[name]
        cases[name] = dict(
            status=item["status"],
            passed=item["admissible"],
            peak=item.get("peak_reaction_nn"),
            work=item.get("delivery_fraction"),
        )
    valid = [v for k, v in cases.items() if k != "half_step"]
    return dict(
        count=len(valid),
        passed=sum(v["passed"] for v in valid),
        trials=cases,
        settings=settings,
        sha256=sha,
    )


def speed_counts(report):
    """Show only the fixed tests for this exact tooth program and mounting."""
    source = report["source"] or {}
    path = Path("reports/large.json")
    config = Path("configs/large.json")
    if source.get("study") != "large-cycle-v1" or not path.is_file() or not config.is_file():
        return None
    study = read(path)
    key = source["variant"]
    program = study["programs"][key]
    placement = report["placement"]
    if (
        source["config_sha256"] != digest(config)
        or program != source["program"]
        or program[2:] != [placement["span"], placement["axial"], placement["clock"]]
        or report["composition"]["atoms"] != study["parts"][key.split("_")[1]]["atoms"]
        or [report[k]["teeth"] for k in ("driver", "follower")] != [16, 32]
    ):
        raise ValueError("Different program from the large-rotor study")
    counts = {}
    for pitch in read(config)["times"]:
        row = study["speeds"][str(pitch)]["summary"][key]
        if row["attempts"] != 32 or not 0 <= row["passed"] <= 32:
            raise ValueError("Incomplete large-rotor sweep")
        counts[str(pitch)] = row["passed"]
    return dict(counts=counts, report_sha256=digest(path))


def open_design(root):
    """Keep the S8–S16 challenge reader fixed and check large designs against their CAD."""
    from . import dynamics, large

    report = read(root / "pair.json")
    src = report["source"] or {}
    if src.get("study") == "installed-pair-v1":
        from . import installed

        return installed.check(root)
    if src.get("study") == "shaft-swap-v1":
        from . import drive_export

        return drive_export.check(root)
    if src.get("study") != "large-cycle-v1":
        return panel.open_pair(root)[:3]
    cfg = Path("configs/large.json")
    plan = read(cfg)
    program = large.arms(plan)[src["variant"]]
    operation = report["operation"]
    files = {"geometry.npz", "pair.xyz", "pair.mol"}
    if report["state"] == "loaded":
        files.add("motion.npy")
    if (
        src["config_sha256"] != digest(cfg)
        or src["program"] != program
        or report["version"] != "rotor-pair-v1"
        or report["state"] not in ("loaded", "unseated_registration")
        or set(report["files"]) != files
        or any(digest(root / k) != report["files"][k] for k in files)
        or operation["pitch_ps"] not in plan["times"]
        or not 0 < abs(operation["load_pn_nm"]) <= 2000
        or operation["support_nn"] != plan["duty"]["support"]
    ):
        raise ValueError("Unexpected large transmission")
    pair, mount = large.build(plan, program, 0)
    phase = report["simulation"].get("initial_phase_teeth", 0.0)
    pose = pair.poses(0, mount.clock + phase, mount.span, mount.axial)
    a, b = pair.driver, pair.follower
    n = len(a.atoms)
    with np.load(root / "geometry.npz", allow_pickle=False) as f:
        if (
            mount != large.Mount(**report["placement"])
            or int(f["driver_count"]) != n
            or [a.key, b.key] != [report[k]["key"] for k in ("driver", "follower")]
            or not np.array_equal(f["atomic_numbers"], np.r_[a.atoms.numbers, b.atoms.numbers])
            or not np.array_equal(f["bonds"], np.vstack((a.bonds, b.bonds + n)))
            or not np.allclose(
                f["body_angstrom"], np.vstack((a.atoms.xyz, b.atoms.xyz)), rtol=0, atol=1e-10
            )
            or not np.allclose(
                pose, report["initial_pose_rad_rad_angstrom_angstrom"], rtol=0, atol=1e-12
            )
            or not np.allclose(
                f["positions_angstrom"],
                np.vstack([r.xyz for r in pair.place(pose)]),
                rtol=0,
                atol=1e-10,
            )
        ):
            raise ValueError("Coordinates or bonds differ from the large-rotor program")
    if "motion.npy" in files:
        data = np.load(root / "motion.npy", mmap_mode="r", allow_pickle=False)
        if (
            report["trajectory_columns"] != list(dynamics.COLUMNS)
            or data.shape != (report["simulation"]["steps"] + 1, len(dynamics.COLUMNS))
            or not np.allclose(data[0, 1:3], pose[:2], atol=1e-12, rtol=0)
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid large gear trajectory")
    return report, pair, mount


def make_entry(root, label):
    report, pair, mount = open_design(root)
    sim = report["simulation"]
    spec = report["source"] or {}
    with np.load(root / "geometry.npz", allow_pickle=False) as data:
        source = data["source_index"]
        n = int(data["driver_count"])
        if not np.all((source >= -1) & (source < 100_000)):
            raise ValueError("Unexpected source IDs")
        ids = base64.b64encode((source + 1).astype("<u4").tobytes()).decode()
    rotors = [
        dict(
            **sites(part, kept),
            cuts=report[name]["recipe"],
            carbon=report[name]["deleted_carbons"],
            removed=report[name]["deleted_sites"],
            added=report[name]["hydrogen_caps"],
            original=part.origin,
            teeth=part.teeth,
        )
        for name, part, kept in (
            ("driver", pair.driver, source[:n]),
            ("follower", pair.follower, source[n:]),
        )
    ]
    item = dict(
        name=label,
        codes=spec.get("codes"),
        study=spec.get("study"),
        rank=spec.get("rank"),
        trials=spec.get("trials", len(spec.get("attempts", ()))),
        selection=spec.get("selection"),
        adapter=spec.get("adapter_sha256"),
        rotors=rotors,
        ids=ids,
        atoms=len(source),
        span=mount.span,
        axial=mount.axial,
        clock=mount.clock,
        initial=report["initial_pose_rad_rad_angstrom_angstrom"][:2],
        operation=report["operation"],
        simulation=sim,
        panel=panel_summary(root, report),
        sweep=speed_counts(report),
        sha256=digest(root / "pair.json"),
        files=dict(report["files"]),
    )
    if spec.get("study") == "installed-pair-v1":
        item.update(
            rank=spec["selected"]["rank"],
            codes=spec["selected"]["cuts"],
            trials=spec["budget"],
            selection="manual" if spec["mode"] == "fixed" else spec["mode"],
            installed_mesh=spec["request"]["brief"]["mesh"],
            adapter=spec["fields_sha256"],
        )
        item["files"]["trials.json"] = spec["trials_sha256"]
        if item["adapter"]:
            item["files"]["fields.json"] = item["adapter"]
            item["adapter"] = read(root / "fields.json")["observations"]["adapter_sha256"]
    if spec.get("study") == "shaft-swap-v1":
        z = np.r_[pair.driver.atoms.xyz[:, 2], pair.follower.atoms.xyz[:, 2] + mount.axial]
        item["shaft"] = dict(
            planes=report["composition"]["tracks"],
            midplane=float((z.min() + z.max()) / 2),
            height=float(np.ptp(z)),
            loads=spec.get("plane_loads"),
            **{k: spec[k] for k in ("program", "flipped", "variant", "trial", "case")},
        )
    if report["state"] != "loaded":
        return item
    trace = np.load(root / "motion.npy", allow_pickle=False)
    peak = int(trace[:, 9].argmax())
    gap = int(trace[:, 8].argmin())
    # Retain every integration step around either extreme for the close-up view.
    extra = [np.arange(max(0, i - 150), min(len(trace), i + 151)) for i in (peak, gap)]
    if "shaft" in item:
        track = np.load(root / "track_forces_nn.npy", mmap_mode="r", allow_pickle=False)
        item["files"]["track_forces_nn.npy"] = spec["plane_sha256"]
        loads = np.linalg.norm(track, axis=2)
        # Local extrema per contact track need not coincide with the total.
        edges = np.linspace(0, len(loads), min(len(loads), 900) + 1, dtype=int)
        extra.extend(i + loads[i:j].argmax(0) for i, j in zip(edges[:-1], edges[1:], strict=True))
    series = samples(trace, pair, sim, bins=900, extra=np.concatenate(extra))
    if "shaft" in item:
        indices = np.rint(series[:, 0] / sim["dt_ps"]).astype(int)
        force = loads[indices]
        if not np.allclose(force.max(0), spec["plane_loads"]["peak_each_nn"]):
            raise ValueError("Missing track maximum")
        item["shaft"]["forces"] = compact(force)
    item["trace"] = compact(series)
    item["duration"] = float(trace[-1, 0])
    item["events"] = {}
    for key, index in (("peak", peak), ("gap", gap)):
        r = trace[index]
        ids = closest(pair, (r[1], r[2], mount.span, mount.axial), sim["sigma_multiplier"])
        if not np.isclose(ids["reduced"], r[8], rtol=1e-9, atol=1e-10):
            raise ValueError("Could not reproduce the contact at the recorded extremum")
        match = np.flatnonzero(series[:, 0] == r[0])
        if len(match) != 1:
            raise ValueError("Missing contact sample")
        item["events"][key] = dict(**ids, frame=series[match[0]].tolist())
    return item


def page(entries):
    first = entries[0]
    for other in entries[1:]:
        if first.get("shaft", {}).get("trial") != other.get("shaft", {}).get("trial"):
            raise ValueError("Use the same shaft assignment and installation")
        if first["operation"] != other["operation"] or [r["original"] for r in first["rotors"]] != [
            r["original"] for r in other["rotors"]
        ]:
            raise ValueError("Use designs with the same parent parts and nominal operation")
    checked = [row["panel"] for row in entries if row["panel"]]
    if any(p["settings"] != checked[0]["settings"] for p in checked):
        raise ValueError("Mismatched robustness challenges")
    content = json.dumps(entries, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "pair_player.html").read_text()
    notice = MOORE_NOTICE.read_text()
    return (
        template.replace("@@ATOMS@@", (HERE / "atoms.js").read_text())
        .replace("@@NOTICE@@", escape(notice))
        .replace("@@DATA@@", content)
    )


def export(folders, output, labels=None):
    if not 1 <= len(folders) <= 16:
        raise ValueError("Choose one to sixteen assemblies")
    if labels is None:
        labels = [f.name.replace("_", " ").replace("-", " ").capitalize() for f in folders]
    if len(labels) != len(folders) or len(set(labels)) != len(folders) or not all(labels):
        raise ValueError("Give each design a different label")
    if output.suffix.lower() != ".html":
        raise ValueError("Choose an .html output file")
    rows = [make_entry(root, name) for root, name in zip(folders, labels, strict=True)]
    text = page(rows)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(text)
    return rows
