"""Run the selected model once per brief and save the legal predictions for CPU replay."""

import argparse
import json
from pathlib import Path

from nanollm.posttrain.inference import Designer
from nanollm.replay import groups, record
from nanollm.search.design import as_example
from nanollm.synthesis import questions, space
from nanollm.synthesis.design import validate


def save_placement(model, dest, manifest, task, source):
    data = json.loads(source.read_bytes())
    spec = data.get("brief", data)
    example = as_example(task, spec)
    file = dest / f"{task}.json"
    result = record(model, task, spec, example.prompt, [example.actions], manifest, file)
    print(file, result.predict(example.prompt, example.actions)["moves"], flush=True)


def save_assembly(model, dest, manifest, sources):
    domain = space.Domain()
    info = json.loads(manifest.read_bytes())
    for source in sources:
        spec = json.loads(source.read_bytes())
        req = validate(spec)
        r = domain.measure((req, space.CENTER, {}, 2, 0.02))
        prompt = questions.prompt(req, r)
        choices = domain.choices(req.window.pair)
        if info["fields"] != list(space.FIELDS) or info["choices"][req.window.pair] != [
            list(m) for m in choices
        ]:
            raise ValueError("Different learned edit menus")
        file = dest / (source.stem + ".json")
        result = record(model, "assembly", spec, prompt, groups(choices), manifest, file)
        ranked, _ = result.products(prompt, choices, 1)
        print(file, space.program_codes(ranked[0]["program"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["placement", "assembly"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--dest", type=Path, default=Path("examples/recordings"))
    p.add_argument("--requests", nargs="+", type=Path, help="Custom assembly requests")
    p.add_argument(
        "--retrofit-plan-sha256",
        help="Record the transfer study on the same loaded assembly checkpoint.",
    )
    args = p.parse_args()
    assembly = args.kind == "assembly"
    if args.retrofit_plan_sha256 and not assembly:
        p.error("--retrofit-plan-sha256 applies only to the assembly model")
    if args.requests and not assembly:
        p.error("--requests applies only to assembly models")
    adapter = args.adapter or Path("artifacts/models") / (
        "nanollm-assembly" if assembly else "nanollm"
    )
    if assembly:
        sources = args.requests or [Path("examples/briefs/assembly.json")]
        outputs = [s.stem for s in sources]
    else:
        inputs = {
            "drive": Path("configs/beam.json"),
            "gear": Path("examples/briefs/gear.json"),
            "bearing": Path("examples/briefs/bearing.json"),
        }
        outputs = list(inputs)
    if len(set(outputs)) != len(outputs) or any(
        (args.dest / f"{name}.json").exists() for name in outputs
    ):
        p.error("Use fresh, distinct recording names")
    if args.retrofit_plan_sha256:
        from nanollm.gears import retrofit_policy, retrofit_study

        root = Path("runs/retrofit")
        plan, recipe, stamp = retrofit_study.check_plan(
            Path("runs/transfer"), root, Path("configs/retrofit.json"), args.retrofit_plan_sha256
        )
    model = Designer.open(adapter, assembly=assembly)
    if assembly:
        save_assembly(model, args.dest, adapter / "assembly.json", sources)
        if args.retrofit_plan_sha256:
            print("Recording fixed-mount transfer proposals", flush=True)
            retrofit_policy.record(plan, recipe, root, stamp, adapter, designer=model)
    else:
        for task, path in inputs.items():
            save_placement(model, args.dest, adapter / "designer.json", task, path)
