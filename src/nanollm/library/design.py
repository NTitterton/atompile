"""Rank a complete library in one forward pass and export a measured rotor pair."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm import replay
from nanollm.gears import exchange
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import questions, space
from nanollm.synthesis.design import validate

from . import physical, ranking


def metadata(folder, *, model=False):
    path = folder / "library.json"
    info = physical.read(path)
    if (
        info["format"] != "assembly-library-v1"
        or info["scoring"] != "conditional-product-v1"
        or info["entries"] != 16
        or info["model"] != info["choice"]["model"]
        or info["revision"] != info["choice"]["revision"]
        or info["fields"] != list(space.FIELDS)
        or info["choice"]["archive"] != info["archive_sha256"]
        or fingerprint(info["archive"]) != info["archive_sha256"]
        or set(info["archive"]) != {"S8-S8", "S8-S16", "S16-S16", "S16-S8"}
        or any(len(v) != info["entries"] for v in info["archive"].values())
        or info["archive"]["S16-S8"] != physical.reverse(info["archive"]["S8-S16"])
        or info["assembly_sha256"] != info["files"]["assembly.json"]
    ):
        raise ValueError("Invalid library metadata")
    if model:
        files = {
            name: digest(folder / name)
            for name in ("adapter_model.safetensors", "adapter_config.json", "assembly.json")
        }
        if (
            files != info["files"]
            or physical.read(folder / "assembly.json")["choice"] != info["choice"]
        ):
            raise ValueError("Exported library does not belong to this adapter")
    return info


def capture(adapter, spec, prompt, menus, folder):
    from nanollm.posttrain.inference import Designer

    info = metadata(adapter, model=True)
    assembly = physical.read(adapter / "assembly.json")
    if (
        assembly["choices"][spec["window"]["pair"]] != [list(m) for m in menus]
        or info["fields"] != assembly["fields"]
    ):
        raise ValueError("Unexpected field choices")
    model = Designer.open(adapter, assembly=True)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = folder / "library.json"
    shutil.copyfile(adapter / "library.json", manifest)
    replay.record(
        model, "assembly", spec, prompt, replay.groups(menus), manifest, folder / "fields.json"
    )


def load(folder, spec, prompt, menus):
    info = metadata(folder)
    reading = replay.Recorded.open(folder / "fields.json", "assembly", spec)
    if (
        reading.data["adapter_sha256"] != digest(folder / "library.json")
        or reading.data["weights_sha256"] != info["files"]["adapter_model.safetensors"]
        or reading.data["model"] != info["model"]
        or reading.data["revision"] != info["revision"]
        or reading.data["checkpoint"] != info["choice"]["recommended"]
    ):
        raise ValueError("Mismatched policy recording")
    fields = reading.validate(prompt, replay.groups(menus))
    programs = physical.programs(validate(spec).window, info["archive"])
    logits = ranking.distribution(menus, [f["logp"] for f in fields], programs)
    return dict(
        adapter_sha256=info["assembly_sha256"],
        library_sha256=digest(folder / "library.json"),
        recorded_sha256=digest(folder / "fields.json"),
        field_mass=[f["mass"] for f in fields],
        trained_motor="plan" in info["choice"].get("tables", {}),
        ranked=sorted(logits, key=lambda x: -x["library_log_probability"]),
    )


def compose(
    spec,
    dest,
    *,
    adapter=None,
    recorded=None,
    lookup=None,
    record_to=None,
    budget=1,
    pitches=None,
    dt=0.01,
    motor=None,
):
    if sum(src is not None for src in (adapter, recorded, lookup)) != 1:
        raise ValueError("Choose a library adapter, a recording folder or the lookup model")
    if record_to is not None and adapter is None:
        raise ValueError("Only a live adapter can make a new recording")
    if (
        dest.exists()
        or record_to is not None
        and (record_to.exists() or record_to.resolve().is_relative_to(dest.resolve()))
    ):
        raise FileExistsError("Use separate new directories for the design and recording")
    if (
        type(budget) is not int
        or not 1 <= budget <= 16
        or pitches is not None
        and (type(pitches) is not int or not 1 <= pitches <= 64)
        or not 0.0025 <= dt <= 0.02
    ):
        raise ValueError("Use 1 to 16 programs, 1 to 64 pitches and a step of 0.0025 to 0.02 ps")
    req = validate(spec)
    domain = space.Domain()
    menus = domain.choices(req.window.pair)
    reference = domain.measure((req, space.CENTER, {}, 2, 0.02))
    prompt = questions.prompt(req, reference)
    if lookup is not None:
        proposals = lookup.rank(req)
    else:
        with tempfile.TemporaryDirectory() as scratch:
            folder = recorded or record_to or Path(scratch) / "record"
            if adapter is not None:
                capture(adapter, spec, prompt, menus, folder)
            proposals = load(folder, spec, prompt, menus)
    if motor is None:
        motor = proposals["trained_motor"]
    if motor:
        from . import motor_deploy
    attempts = []
    for entry in proposals["ranked"][:budget]:
        p = entry["program"]
        if motor:
            trial = motor_deploy.screen(domain, req, p)
        else:
            trial = reference if p == list(space.CENTER) else domain.measure((req, p, {}, 2, 0.02))
        attempts.append(dict(**entry, codes=space.program_codes(p), screen=trial))
    j = max(range(budget), key=lambda i: attempts[i]["screen"]["utility"])
    selected = attempts[j]
    program = selected["program"]
    d, f = req.window.pair.split("-")
    _, mount = domain.build(req.window, program)
    method = "neighbors" if lookup is not None else "joint"
    rule = "greedy"
    if budget > 1:
        rule = "best_four_pitch_motor_utility" if motor else "best_two_pitch_utility"
    provenance = dict(
        request=req.record(),
        reference=reference,
        prompt=prompt,
        **proposals,
        attempts=attempts,
        drive="steady_torque" if motor else "prescribed_speed",
        selection=f"{method}_{rule}",
        rank=j + 1,
        program=program,
        codes=selected["codes"],
        library_index=selected["library_index"],
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".compose-") as work:
        stage = Path(work) / "design"
        data = exchange.package(
            stage,
            domain.parts[d][program[0]],
            domain.parts[f][program[1]],
            mount,
            req,
            pitches=pitches,
            dt=dt,
            provenance=provenance,
        )
        files = dict(pair_sha256=digest(stage / "pair.json"))
        if motor:
            data["motor"] = motor_deploy.qualify(stage)
            files["motor_sha256"] = digest(stage / "motor.json")
        atomic_json(stage / "design.json", dict(**provenance, **files))
        stage.rename(dest)
    return data
