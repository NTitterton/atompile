"""Replay the adapters' recorded proposals from a clean, offline AtomPile workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from atompile import integrity, workspace
from atompile.fetch import atomic_json, digest
from nanollm.replay import Recorded

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
RECORDINGS = EXAMPLES / "recordings"
DEFAULT = Path("artifacts/snapshots/v1")
STUDIES = ("placement", "assembly", "revision", "force", "library", "motor", "commission")


def read(path):
    return json.loads(path.read_bytes())


def recording_key(path, task, adapter):
    """Bind the probability table to the actual adapter files. CLI replay checks the prompt."""
    row = read(path)["observations"]
    Recorded.open(path, "assembly" if task == "library" else task, row["request"])
    doc = adapter / {"assembly": "assembly.json", "library": "library.json"}.get(
        task, "designer.json"
    )
    if task == "library" and digest(path.with_name("library.json")) != digest(doc):
        raise ValueError("Recording uses a different library of whole programs")
    m = read(doc)
    if (
        row["model"] != m["model"]
        or row["revision"] != m["revision"]
        or row["adapter_sha256"] != digest(doc)
        or row["weights_sha256"] != digest(adapter / "adapter_model.safetensors")
        or row["checkpoint"] != m["choice"]["recommended"]
    ):
        raise ValueError(f"Different adapter for {path.name}")
    return digest(path)


def verify_contact_records(data, adapter, path):
    """Recover all 128 model predictions and 1,536 measured energies in the local frame."""
    import pyarrow.parquet as pq

    from nanollm.local_axes import ACTIONS, STEPS
    from nanollm.replay import fingerprint

    archive = read(path)
    rows = archive["data"]
    doc = adapter / "designer.json"
    chosen = read(doc)["choice"]["recommended"]
    score = read(adapter / "test.json")["results"]["contacts_local"][chosen]
    if (
        rows["format"] != "local-contact-v1"
        or rows["policy"] != chosen
        or rows["revision"] != read(doc)["revision"]
        or rows["adapter_sha256"] != digest(doc)
        or archive["sha256"] != fingerprint(rows)
        or rows["inputs"] != read(data / "provenance/steps/questions.json")
        or rows["predictions"] != score["predictions"]
    ):
        raise ValueError("Different recorded force adapter or test")
    steps = data / "data/contact_steps/diagnostic/contact_steps.parquet"
    questions = data / "data/contacts_local/diagnostic/contacts_local.parquet"
    files = read(data / "manifest.json")["files"]
    for item in (steps, questions):
        if digest(item) != files[item.relative_to(data).as_posix()]["sha256"]:
            raise ValueError("Mismatched contact table")
    if digest(questions) != rows["inputs"]["contacts_local"]:
        raise ValueError("Different contact questions")
    panel = pq.ParquetFile(steps).read().to_pylist()
    lookup = {
        (r["fragment"], r["center"], r["step_angstrom"], r["answer"]): r["change_ev"]
        for r in panel
        if r["frame"] == "local"
    }
    examples = pq.ParquetFile(questions).read().to_pylist()
    if len(panel) != 3072 or len(lookup) != 1536 or len(examples) != 128:
        raise ValueError("Missing contact measurements")
    predictions = []
    for ex, row in zip(examples, rows["responses"], strict=True):
        center = ex["source_rows"][0]
        fragment = ex["source"]
        if fragment not in {
            "h15558-2-damped",
            "h15558-2-opened",
            "h15703-2-damped",
            "h15703-2-opened",
        }:
            raise ValueError("Unknown fragment")
        energies = {str(s): [lookup[fragment, center, s, a] for a in ACTIONS] for s in STEPS}
        if (
            row["center"] != center
            or row["id"] != ex["id"]
            or row["frame"] != digest(EXAMPLES / "contacts" / (fragment + ".xyz"))
            or row["energy_ev"] != energies
        ):
            raise ValueError("Altered local frame, prediction or energy")
        predictions.append({k: row[k] for k in ("id", "choice", "probability", "legal_mass")})
    raw = json.dumps(predictions, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if hashlib.sha256(raw.encode()).hexdigest() != rows["predictions"]:
        raise ValueError("Predictions differ from the selected model")
    return digest(path)


def cli(cwd, *args):
    env = dict(os.environ)
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-m", "nanollm.cli", *args],
        env=env,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
    )
    if completed.returncode:
        raise RuntimeError(f"Replay failed during {args[0]}\n{completed.stdout}")


def placement(dest, key):
    d = read(dest / "design.json")
    structure = d["structure"]
    if "unavailable" in structure:
        atoms = 0
    else:
        xyz = dest / "design.xyz"
        atoms = structure["first_atoms"] + structure["second_atoms"]
        if digest(xyz) != structure["sha256"] or int(xyz.read_text().splitlines()[0]) != atoms:
            raise ValueError("Changed placement coordinates")
    return dict(
        recordings=key,
        attempts=[a["code"] for a in d["attempts"]],
        selected=d["best"],
        passed=d["all_conditions_pass"],
        atoms=atoms,
        sha256=digest(dest / "design.json"),
    )


def run(work, results, studies, models, data):
    beam = REPO / "configs/beam.json"
    report = {}
    if "placement" in studies:
        for task in ("bearing", "gear", "drive"):
            brief = beam if task == "drive" else EXAMPLES / "briefs" / (task + ".json")
            recording = RECORDINGS / (task + ".json")
            key = recording_key(recording, task, models["placement"])
            dest = results / task
            cli(work, "design", task, brief, dest, "--recorded", recording, "--budget", "5")
            report[task] = placement(dest, [key])
    if "assembly" in studies:
        recording = RECORDINGS / "assembly.json"
        key = recording_key(recording, "assembly", models["assembly"])
        for budget, prior in ((1, False), (8, False), (1, True)):
            dest = results / ("assembly-prior" if prior else f"assembly-{budget}")
            cli(
                work,
                "synthesize",
                EXAMPLES / "briefs/assembly.json",
                dest,
                "--recorded",
                recording,
                "--budget",
                str(budget),
                *(["--adjust-edit-prior"] if prior else []),
            )
            d, pair = read(dest / "design.json"), read(dest / "pair.json")
            if (
                digest(dest / "pair.json") != d["pair_sha256"]
                or d["recorded_sha256"] != key
                or len(d["attempts"]) != budget
                or (d.get("edit_prior") == "teacher-slot-mixture-v1") != prior
                or any(digest(dest / k) != v for k, v in pair["files"].items())
            ):
                raise ValueError("Changed assembly package")
            report[dest.name] = dict(
                recordings=[key],
                selected=d["codes"],
                rank=d["rank"],
                passed=pair["simulation"]["admissible"],
                sha256=digest(dest / "design.json"),
            )
    for program_task, name in (("library", "assembly"), ("motor", "motor")):
        if program_task not in studies:
            continue
        folder = EXAMPLES / "library" / name
        key = recording_key(folder / "fields.json", "library", models[program_task])
        menu = digest(folder / "library.json")
        for budget in (1, 4):
            dest = results / f"{program_task}-{budget}"
            cli(
                work,
                "compose",
                EXAMPLES / "briefs/assembly.json",
                dest,
                "--recorded",
                folder,
                "--budget",
                str(budget),
            )
            d, pair = read(dest / "design.json"), read(dest / "pair.json")
            ranked = d["ranked"]
            tried = d["attempts"]
            if (
                digest(dest / "pair.json") != d["pair_sha256"]
                or d["recorded_sha256"] != key
                or d["library_sha256"] != menu
                or d["adapter_sha256"] != digest(models[program_task] / "assembly.json")
                or d["trained_motor"] != (program_task == "motor")
                or d["drive"]
                != ("steady_torque" if program_task == "motor" else "prescribed_speed")
                or sorted(k["library_index"] for k in ranked) != list(range(16))
                or len(tried) != budget
                or any(
                    t["program"] != r["program"]
                    for t, r in zip(tried, ranked[:budget], strict=True)
                )
                or any(digest(dest / k) != v for k, v in pair["files"].items())
            ):
                raise ValueError("Changed whole-program assembly")
            j = max(range(budget), key=lambda i: tried[i]["screen"]["utility"])
            if d["rank"] != j + 1 or any(
                d[k] != tried[j][k] for k in ("codes", "program", "library_index")
            ):
                raise ValueError("Changed whole-program selection")
            simulation = pair["simulation"]
            if program_task == "motor":
                simulation = read(dest / "motor.json")
                if (
                    d["motor_sha256"] != digest(dest / "motor.json")
                    or simulation["pair_sha256"] != d["pair_sha256"]
                    or "trace_sha256" in simulation
                    and simulation["trace_sha256"] != digest(dest / "motor.npz")
                ):
                    raise ValueError("Changed powered measurement")
                # Independently reconstruct from geometry without any policy code.
                check = dest / "independent.json"
                cli(work, "torque", dest, "--stiffness", "100", "--dt", "0.01", "--report", check)
                if read(check) != {k: v for k, v in simulation.items() if k != "trace_sha256"}:
                    raise ValueError("Motor replay changed")
            report[dest.name] = dict(
                recordings=[key, menu],
                selected=d["codes"],
                rank=d["rank"],
                passed=simulation["admissible"],
                sha256=digest(dest / "design.json"),
            )
    if "revision" in studies:
        folder = EXAMPLES / "revisions/beam"
        keys = [
            recording_key(
                folder / f"call-{n}.json", "drive", models["placement" if n == 1 else "revision"]
            )
            for n in range(1, 6)
        ]
        dest = results / "revision"
        cli(work, "revise", beam, dest, "--recorded", folder)
        report["revision"] = placement(dest, keys)
        if (
            "drive" in report
            and report["drive"]["attempts"][0] != report["revision"]["attempts"][0]
        ):
            raise ValueError("Different opening in placement and revision")
    if "commission" in studies:
        dest = results / "commission"
        folder = models["commission"]
        recording = EXAMPLES / "commission/prediction.json"
        key = recording_key(recording, "drive", folder)
        config = work / "configs/commission.json"
        config.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(folder / "training/commission.json", config)
        cli(work, "commission", folder.resolve() / "motor.json", dest, "--recorded", recording)
        d = read(dest / "commission.json")
        reference = read(folder / "forward.json")
        if (
            d["code"] != reference["replayed_action"]
            or d["program"] != reference["program"]
            or any(digest(dest / name) != sha for name, sha in d["files"].items())
        ):
            raise ValueError("Changed commissioning decision or geometry")
        report["commission"] = dict(
            recordings=[key],
            selected=d["code"],
            atoms=d["atoms"],
            program=d["program"],
            admissible=d["metrics"]["admissible"],
            credit=d["metrics"]["credit"],
            sha256=digest(dest / "commission.json"),
        )
    if "force" in studies:
        dest = results / "force"
        recording = EXAMPLES / "contacts/moves.json"
        key = verify_contact_records(data, models["force"], recording)
        cli(
            work,
            "step",
            EXAMPLES / "contacts/h15558-2-damped.xyz",
            dest,
            "--center",
            "28",
            "--recorded",
            recording,
        )
        d = read(dest / "step.json")
        if digest(dest / "moved.xyz") != d["output_sha256"]:
            raise ValueError("Changed stepped coordinates")
        report["force"] = dict(
            recordings=[key],
            selected=d["answer"],
            change_ev=d["measured_gfn2_xtb_delta_ev"],
            sha256=digest(dest / "step.json"),
        )
    return report


def indexed(dataset, models, index):
    """Check already audited snapshots without importing the training stack."""
    stamp = digest(index)
    source = integrity.verify(dataset, index=index)
    if source["name"] not in ("machines", "atompile") or source["kind"] != "dataset":
        raise ValueError("Expected AtomPile or AtomPile Machines")
    if source["name"] == "machines":
        parent = read(index)["snapshots"].get("atompile", {}).get("sha256")
        if source.get("edition") != "machines" or source["parent"] != parent:
            raise ValueError("Different Machines parent")
    hashes = {}
    for key, path in models.items():
        verified = integrity.verify(path, index=index)
        expected = "nanollm" if key == "placement" else f"nanollm-{key}"
        if verified["name"] != expected or verified["kind"] != "adapter":
            raise ValueError(f"Wrong indexed adapter for {key}")
        hashes[key] = verified["sha256"]
    if stamp != digest(index):
        raise ValueError("Snapshot index changed during verification")
    return source["sha256"], hashes, stamp


def main(a):
    output = a.output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    required = set(a.studies)
    if "revision" in required:
        required.add("placement")
    models = {
        key: a.models / ("nanollm" if key == "placement" else f"nanollm-{key}")
        for key in STUDIES
        if key in required
    }
    if a.index:
        sha, hashes, stamp = indexed(a.dataset, models, a.index)
    else:
        from nanollm.posttrain.publication import verify

        hashes = {k: verify(v, reader=False)["sha256"] for k, v in models.items()}
        sha = digest(a.dataset / "manifest.json")
    if a.receipt:
        receipt = read(a.receipt)
        if sha != receipt["dataset"]["sha256"] or any(
            receipt["models"][k]["sha256"] != v for k, v in hashes.items()
        ):
            raise ValueError("Model or dataset is not the pinned release")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        work, results = root / "work", root / "examples"
        tasks = []
        if "placement" in a.studies:
            tasks.extend(("bearing", "gear", "drive"))
        elif "revision" in a.studies:
            tasks.append("drive")
        if any(k in a.studies for k in ("assembly", "library", "motor", "commission")):
            tasks.append("assembly")
        if tasks:
            info = workspace.restore(a.dataset, work, tasks, ("train",), sha256=sha)
        else:
            work.mkdir()
            info = dict(manifest_sha256=sha, tasks=[], files=0, bytes=0, splits=[])
        results.mkdir()
        checks = run(work, results, a.studies, models, a.dataset)
        report = dict(source=info, models=hashes, cases=checks)
        if a.index:
            report["index_sha256"] = stamp
        atomic_json(results / "replay.json", report)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        results.rename(output)
    for key, case in checks.items():
        print(key, case["selected"], output / key)
    print(len(checks), "cases verified", output / "replay.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New directory for the replayed designs")
    p.add_argument("--dataset", type=Path, default=DEFAULT / "atompile")
    p.add_argument("--models", type=Path, default=DEFAULT)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    pin = p.add_mutually_exclusive_group()
    pin.add_argument("--receipt", type=Path, help="Pin to an existing check_bundle.py report")
    pin.add_argument(
        "--index", type=Path, help="Recheck all files against a trusted release index without Torch"
    )
    main(p.parse_args())
