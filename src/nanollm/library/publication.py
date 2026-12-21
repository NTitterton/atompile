"""Consumer checks and deployment instructions for the finite assembly library."""

from __future__ import annotations

from atompile.fetch import digest
from nanollm.synthesis import space

from . import design, physical


def programs(info, sample):
    """Preproject the example to make the joint readout usable with standard PEFT tooling."""
    req = space.Request.read(sample["input"])
    moves = physical.programs(req.window, info["archive"])
    codes = [space.program_codes(p) for p in moves]
    indexes = [
        [menu.index(k) for menu, k in zip(sample["menus"], row, strict=True)] for row in codes
    ]
    return dict(archive=info["archive_sha256"], codes=codes, indices=indexes)


def check(path, report, sample):
    info = design.metadata(path, model=True)
    choice = info["choice"]
    files = dict(info["files"], **{"library.json": digest(path / "library.json")})
    if (
        report["choice"] != choice
        or report["adapter"] != files
        or report["version"] != info["format"]
        or report["familiar"]["requests"] != 96
        or report["reversed"]["requests"] != 32
        or report["training"]["rl"]["duels"] != choice["contests"]["duels"]
        or programs(info, sample) != physical.read(path / "programs.json")
    ):
        raise ValueError("Wrong model, assembly library, example or operating grid")


def content(report):
    lines = [
        "| Mesh order | Policy | Mean utility | Passes | All four |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for group in ("familiar", "reversed"):
        result = report[group]
        for k, v in result["methods"].items():
            lines.append(
                f"| {group} | {k.replace('_', ' ')} | {v['score']:.4f} | "
                f"{v['pass_count']:g}/{result['conditions']} | {v['all_pass']:g}/{result['requests']} |"
            )
    delta = report["familiar"]["comparisons"]["recommended-restricted"]["score"]
    lo, hi = delta["interval"]
    return (
        "nanoLLM · Whole gear programs",
        "Choose one complete five-field program from 16 designs, including the uncut center. "
        "Project the [library](library.json) into the requested mounting range first. The model "
        "scores each complete program by summing the five field log probabilities. "
        "The largest sum wins. Independent field maxima can yield an out-of-library design.",
        "nanollm compose examples/briefs/assembly.json my-design --adapter artifacts/snapshots/v1/nanollm-library",
        "This study continues the selected five-field assembly adapter. It builds libraries on "
        "the training meshes, using two-pitch results on 24 supervision windows per mesh. "
        "For 6,912 supervised prompts we teach the best robust library choice. Self-play uses "
        "the 768 separate requests with three-pitch outcomes and saved opponents. "
        "Validation uses 72 requests over six pitches. All three stages reuse earlier prompts "
        "and apply new physical measurements. Self-play matches reuse a fixed outcome table.",
        "We assessed 96 requests on familiar mesh orders and 32 on the reversed order. "
        "Each faces a full nominal cycle, misalignment, overload and a cold reversal. "
        "Restricted uses the earlier adapter with the same 16 options. Uniform is its menu's "
        "exact uniform expectation. Oracle sees the outcomes before choosing. "
        f"The selected policy's mean utility minus restricted on familiar orders was "
        f"{delta['difference']:+.4f} with a 95% paired interval of [{lo:+.4f}, {hi:+.4f}]. "
        "This comparison measures the effect of retraining on the same action set.",
        lines,
    )


def joint_example():
    return """For this adapter, the field values above are intermediate predictions. Complete the example with the [16 projected programs](programs.json). Each row contains one local index per field.

```python
programs = json.loads((folder / "programs.json").read_text())
scores = torch.zeros(len(programs["codes"]), device=z.device, dtype=torch.float64)
for legal, column in zip(
    sample["allowed_token_ids"], zip(*programs["indices"], strict=True), strict=True,
):
    scores += z[legal].log_softmax(-1).double()[list(column)]
best = scores.argmax().item()
print(programs["codes"][best], scores.softmax(0)[best].item())
```

Use the project command to build a different menu when the requested placement changes.
"""
