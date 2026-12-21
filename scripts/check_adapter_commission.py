"""Run a fresh reconstruction with both PEFT and the native reader."""

import torch
from transformers import AutoConfig

from atompile.fetch import atomic_json
from nanollm.posttrain import interoperability, packed, publication
from nanollm.posttrain.text import Encoding
from nanollm.transmission import commission as study
from nanollm.transmission import commission_choices as choices

if __name__ == "__main__":
    root = choices.MODEL
    info = study.read(root / "designer.json")
    sample = study.read(root / "example.json")
    seal = study.read(study.ROOT / "sealed.json")
    spec = study.read(study.ROOT / "recipe.json")
    reading = study.read(study.filename(study.ROOT, ("test", 0, "read", "111")))["result"]
    prompt = choices.prompt(spec["windows"]["test"][0], reading)
    if sample["prompt"] != prompt or sample["menus"] != [list(study.CODES)]:
        raise ValueError("Unexpected first deployment prompt")
    encoder = Encoding("gpt-oss")
    checkpoint = publication.checkpoint("gpt-oss")
    torch.cuda.set_per_process_memory_fraction(0.8)
    cfg = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model = packed.gpt_oss(checkpoint, cfg).eval()
    result = interoperability.compare(model, root, info, sample, encoder)
    result["sealed_action"] = seal["predictions"]["recommended"][0]
    response = result["fields"][0]
    result["replayed_action"] = response["native"]["moves"][0]
    result["agrees_with_seal"] = result["replayed_action"] == result["sealed_action"]
    result["program"] = study.program(
        spec["plan"], spec["windows"]["test"][0], result["replayed_action"]
    )
    atomic_json(study.PLAN.parents[1] / "reports" / "reader-commission.json", result)
    print(
        "expected",
        result["sealed_action"],
        "read",
        result["replayed_action"],
        "PEFT",
        response["peft"]["moves"][0],
        "total variation",
        response["total_variation"],
    )
