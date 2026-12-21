"""Replay a validation-selected adapter on one public example through both readers."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig

from atompile.fetch import atomic_json
from nanollm.posttrain import interoperability, packed, publication
from nanollm.posttrain.text import Encoding

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["placement", "assembly", "force", "revision", "library"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    assembly = args.kind in {"assembly", "library"}
    root = args.adapter or Path("artifacts/models") / (
        "nanollm" if args.kind == "placement" else "nanollm-" + args.kind
    )
    info = publication.load(root / ("assembly.json" if assembly else "designer.json"))
    if ("archive" in info["choice"]) != (args.kind == "library"):
        p.error("Wrong whole-program adapter")
    if (info["choice"].get("format") == "local-force-v1") != (args.kind == "force"):
        p.error("Wrong adapter for the task")
    if (info["choice"].get("format") == "drive-revision-v1") != (args.kind == "revision"):
        p.error("Wrong revision policy")
    encoder = Encoding("gpt-oss")
    sample = publication.proposal_example(assembly, encoder, info)
    if (root / "example.json").is_file():
        supplied = publication.load(root / "example.json")
        if supplied != sample:
            raise ValueError("The portable example changed")
    source = publication.checkpoint("gpt-oss")
    torch.cuda.set_per_process_memory_fraction(0.80)
    cfg = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    model = packed.gpt_oss(source, cfg).eval()
    report = interoperability.compare(model, root, info, sample, encoder)
    output = args.report or Path("reports") / f"reader-{args.kind}.json"
    atomic_json(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "fields"}))
    for field in report["fields"]:
        print(
            field["field"],
            field["native"]["moves"][0],
            field["peft"]["moves"][0],
            field["total_variation"],
        )
