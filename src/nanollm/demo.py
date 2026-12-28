"""Two stock rotors, one recorded model prediction and optional custom assembly."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import atompile
from atompile.fetch import atomic_json, digest
from atompile.resources import DRIVE_PREVIEW

# The uncompressed MMP hashes identify the inputs even if a new gzip tool is used.
PARTS = {
    "S8": "f800fd56f92da72604dbe0fa81ac773b7160662d58791d28fe9d1ae96ae4c99f",
    "S16": "e485baaf8929d3b8df4243145e30aac547f67f62a5f0cee098d4bcf3550329c2",
}
BRIEF = Path("examples/briefs/assembly.json")
RECORD = Path("examples/recordings/assembly.json")
CONDITIONS = Path("configs/beam.json")
NOTICE = Path("third_party/Diamond_Machine_Parts.LICENSE")
FILES = {
    BRIEF: "011d024cd8a925e0dc5c1d3e82c83d14a4a79efa8a4afa2b4263652a50ccf8cd",
    RECORD: "8c42d34c98df938af2fb1085239af8e6bba010e6f9c92499005befab4b97f96c",
    CONDITIONS: "4b64bac3107cc22540a39a49276d02e3fe176e892eabb1edf6f4ff36eb06c471",
    NOTICE: "43ff979cc21be8d41bd92072ef0e5b81b44432f9cd932869659436d6e643c5af",
}


def inputs(work, source):
    """Stage two MMP records using the same reader and schema as the full CAD build."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nanollm import reference
    from nanollm.gears.parts import PARTS as names
    from nanollm.gears.parts import REFERENCE

    for rel, sha in FILES.items():
        if digest(source / rel) != sha:
            raise ValueError(f"Unexpected demo input {rel}")
        (work / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / rel, work / rel)
    path = work / REFERENCE
    path.parent.mkdir(parents=True)
    with pq.ParquetWriter(path, reference.REFERENCE, compression="zstd") as writer:
        for key, sha in PARTS.items():
            with gzip.open(source / "examples/drive" / (key + ".mmp.gz"), "rb") as stream:
                blob = stream.read(1_000_000)
            if hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError(f"Changed {key} CAD")
            row = reference.parse_mmp(blob, names[key][0])
            writer.write_table(
                pa.Table.from_pylist([dict(row, also_in=[])], schema=reference.REFERENCE)
            )


def kernels(work, *, motor=False, steady=False):
    """Keep the installed package, the user's working tree and active simulator builds intact."""
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        raise RuntimeError("Install a C11 compiler or point CC at its executable")
    # The original modules load the shared libraries next to their Python sources.
    # Run a private copy so this also works from a read-only wheel installation.
    for pkg in (Path(__file__).resolve().parent, Path(atompile.__file__).resolve().parent):
        sources = list(pkg.rglob("*"))
        for src in sources:
            if (
                src.suffix in {".py", ".c", ".js", ".html"}
                and "_assets" not in src.relative_to(pkg).parts
                and not src.is_symlink()
                and src.is_file()
            ):
                dest = work / pkg.name / src.relative_to(pkg)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
    builds = [("gears", "contact"), ("gears", "trajectory")]
    if motor:
        builds.append(("transmission", "coupled"))
    if steady:
        builds.append(("transmission", "torque"))
    for module, name in builds:
        subprocess.run(
            [
                str(Path(compiler).absolute()),
                "-O3",
                "-std=c11",
                "-fPIC",
                "-shared",
                "contact_checked.c" if name == "contact" else f"{name}.c",
                "-lm",
                "-o",
                f"_{name}.so",
            ],
            cwd=work / "nanollm" / module,
            check=True,
        )


def invoke(work, args, *, lookup=False):
    """Run one of the two bundled simulations without changing the parent's cwd."""
    run = (
        "from nanollm.library.lookup import worker as run"
        if lookup
        else "from nanollm.demo import compare as run"
    )
    # User data travels on stdin. The module and entry point are fixed here.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            f"import sys,json\nsys.path.insert(0,'.')\n{run}\nrun(*json.load(sys.stdin))",
        ],
        cwd=work,
        input=json.dumps(args, allow_nan=False),
        text=True,
        check=True,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        },
    )


def compare(program, challenge, workers):
    """Run inside the isolated working directory with all model inputs pinned."""
    from nanollm import reference
    from nanollm.gears import pair_view, panel
    from nanollm.synthesis.design import design
    from nanollm.synthesis.space import Domain

    brief = json.loads(BRIEF.read_bytes())
    plan = json.loads(CONDITIONS.read_bytes())
    folder = Path("out")
    folder.mkdir()
    files = {BRIEF: "brief.json", RECORD: "prediction.json", NOTICE: NOTICE.name}
    labels = {"greedy": "Original ranking", "adjusted": "Adjusted ranking"}
    if program:
        labels["custom"] = "Your program"
    if challenge:
        files[CONDITIONS] = "conditions.json"
    for source, name in files.items():
        shutil.copyfile(source, folder / name)
    domain = Domain()
    results = {}
    for key, label in labels.items():
        root = folder / key
        model = key != "custom"
        report = design(
            brief,
            root,
            recorded=RECORD if model else None,
            manual=None if model else program,
            adjust_edit_prior=key == "adjusted",
            domain=domain,
        )
        trial = report["simulation"]
        result = results[key] = dict(
            codes=report["source"]["codes"],
            atoms=report["composition"]["atoms"],
            pair_sha256=digest(root / "pair.json"),
            status=trial["status"],
            admissible=trial["admissible"],
            peak_reaction_nn=trial.get("peak_reaction_nn"),
            support_nn=brief["support"],
            delivery_fraction=trial.get("delivery_fraction"),
        )
        print(label, *result["codes"], f"· {result['atoms']:,} atoms", flush=True)
        details = ["Passed" if result["admissible"] else "Failed", trial["status"]]
        if result["peak_reaction_nn"] is not None:
            details.append(
                f"{result['peak_reaction_nn']:.2f} nN peak ({brief['support']} nN limit)"
            )
        if result["delivery_fraction"] is not None:
            details.append(f"{result['delivery_fraction']:.1%} delivery")
        print("  " + " · ".join(details), flush=True)
        if challenge:
            summary = panel.challenge(root, plan, workers)
            counts = summary["primary"]
            result.update(stresses=counts, refined_pass_equal=summary["refined_pass_equal"])
            print(
                f"  {counts['passed']}/{counts['attempts']} passed, mean delivery with failures at zero {counts['unconditional_delivery']:.2%}",
                flush=True,
            )
    pair_view.export(
        [folder / k for k in labels], folder / "comparison.html", list(labels.values())
    )
    atomic_json(
        folder / "summary.json",
        dict(
            revision=reference.REVISION,
            cad_sha256=PARTS,
            files={name: FILES[p] for p, name in files.items()},
            physics={
                name: digest(Path("nanollm/gears") / name)
                for name in (
                    "contact.c",
                    "contact_checked.c",
                    "trajectory.c",
                    "_contact.so",
                    "_trajectory.so",
                    "tandem.py",
                    "dynamics.py",
                )
            },
            comparison=results,
            viewer_sha256=digest(folder / "comparison.html"),
        ),
    )


def run(dest, program=None, challenge=False, workers=2):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new directory for the comparison")
    if not 1 <= workers <= 12:
        raise ValueError("Use 1 to 12 workers")
    if program is not None and (
        len(program) != 5
        or any(
            len(s) != 3 or not s.isascii() or not s.isdigit() or s[0] != str(i)
            for i, s in enumerate(program)
        )
    ):
        raise ValueError("Expected five three-digit codes in order, e.g. 001 102 204 303 404")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        inputs(work, DRIVE_PREVIEW.parents[2])
        if program:
            fields = json.loads((work / RECORD).read_bytes())["observations"]["fields"]
            for code, field in zip(program, fields, strict=True):
                if code not in field["codes"]:
                    menu = " ".join(field["codes"])
                    raise ValueError(f"Unknown code {code}. Choose a code in {menu}")
        kernels(work)
        invoke(work, [program, challenge, workers])
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"{dest} appeared during simulation")
        (work / "out").rename(dest)
    print(dest / "comparison.html")
