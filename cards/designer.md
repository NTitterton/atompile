---
base_model: {{BASE}}
base_model_relation: adapter
library_name: peft
language:
- en
tags:
- lora
- gpt-oss
- materials-science
- reinforcement-learning
---

# {{TITLE}}

{{SCOPE}}

This is a private release candidate. The adapter requires [{{BASE}}](https://huggingface.co/{{BASE}}/tree/{{REV}}) at revision `{{REV}}`. The package contains only the adapter, examples, metadata, receipts and notices. The model files are in Safetensors format. No custom Hub code is needed to read them.

## Try one proposal

Use the project checkout and the pinned local base checkpoint to reproduce the example proposal.

```sh
{{COMMAND}}
```

For a minimal model-only readout, run this next to the adapter with a locally supported MXFP4 runtime and enough memory for the base model. `example.json` includes the exact rendered prompt and token IDs. The next-token decision is constrained. Decode each field from the same final position using its own legal menu. Keep any leading zeros in geometry codes.

```python
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

folder = Path(".")
sample = json.loads((folder / "example.json").read_text())
base = AutoModelForCausalLM.from_pretrained(
    "{{BASE}}", revision="{{REV}}", dtype="auto", device_map="auto",
    trust_remote_code=False, local_files_only=True,
)
model = PeftModel.from_pretrained(base, str(folder), local_files_only=True).eval()
ids = torch.tensor([sample["input_ids"]], device=model.get_input_embeddings().weight.device)
with torch.inference_mode():
    z = model(input_ids=ids, use_cache=False).logits[0, -1].float()
for key, menu, legal in zip(
    sample["fields"], sample["menus"], sample["allowed_token_ids"], strict=True,
):
    scores = z[legal].softmax(-1)
    i = scores.argmax().item()
    print(key, menu[i], scores[i].item())
```

The reference evaluation uses the project's packed inference path. Check tensor equality, action rankings and allowed mass when changing kernels or batch shapes. The printed values are conditional probabilities within a menu. They do not estimate the probability of mechanical success.

## Training and validation

We trained {{PARAMETERS}} parameters in the last {{DEPTH}} layers' attention projections and a sparse output adapter. The base weights stayed frozen. We reused the input to the first adapted layer, then recomputed the remaining layers at every update. The saved output factor has {{VOCAB}} rows, with zero updates outside {{ROWS}} action tokens.

{{TRAINING}}

| Stage | Epochs | Updates | Prompt tokens processed | Duels |
| --- | ---: | ---: | ---: | ---: |
{{STAGES}}

The deployed checkpoint is **{{PICK}}** from epoch **{{EPOCH}}**. Selection used validation data before opening the test set. The best supervised score was {{SFT}}. The best post-update self-play score was {{RL}}. Token counts include repeated passes. See [the audit](audit.json) for the selected weights' digest and comparison with the training representation.

## Held-out results

{{MEASURE}}

{{RESULTS}}

[Full test report](test.json) · [Example input](example.json) · [Decoder settings]({{METADATA}}) · [Training receipts](training/) · [File hashes](manifest.json)

## Scope and limitations

This model ranks a small menu for a specific task. It cannot design arbitrary machines from prose. Similar structures may exist in the base model's pretraining data. All performance estimates use simulation. Reactive forces, temperature, mounting assumptions and numerical integration can change a verdict. Check any proposed mechanism or atomic displacement with independent physics. A move that follows a force can increase energy at finite step size. A passing mechanical screen gives no evidence of manufacturability.

The parent checkpoint's [license](provenance/base/LICENSE) and [usage policy](provenance/base/USAGE_POLICY) apply to the base. The [component notice](provenance/Diamond_Machine_Parts.LICENSE) credits Tom Moore. Before distributing these weights, review the source terms, choose a license for the new work and specify the corresponding AtomPile version.
