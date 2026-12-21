# AtomPile Cycle Inputs

Start from a gear request, five proposed placements and the prompt state of GPT-OSS-120B. Learn to select a placement on a CPU. You do not have to run the language model again. Each row has one request and all five sets of short test measurements. Long-cycle motion, grades and training targets live separately.

{{COUNTS}}

## Read one request

```python
from datasets import load_dataset

inputs = load_dataset("./cycle-inputs", name="inputs", split="train", streaming=True)
row = next(iter(inputs))
print(row["id"], row["mesh"], row["prompt"])
print(len(row["hidden"]))
for option in row["proposals"]:
    print(option["rank"], option["code"], option["logp"], option["short"]["all_passed"])
```

## How to use it

- Use `id` to join the training requests with the `episodes` table of AtomPile Cycle Play. Check that the prompt and all five codes match in order. Each list position is an action. Codes are three characters and may start with zero.
- The 4,800 training rows come from the v1 self-play split. Hold out whole gear pairs within these rows for development. The 96 test requests concern three different gear pairs. Use the test features only for frozen predictions. The test trials have a separate evaluation record. The requests overlap the nanoLLM placement and five-proposal studies.
- `hidden` is the 2,880-dimensional final prompt state of the **unmodified base model**, widened exactly from BF16 to float32. Use it to fit an output layer for these requests. A new prompt requires new inference. These vectors do not contain per-token states, attention caches or the language model weights.
- The **v1 placement adapter** produced the proposals after supervised training and four self-play epochs. The frozen base state and these proposals therefore represent different networks. The adapter already trained on the short tests from the training requests. This is a study of selection within its five choices. All 75 options are needed to assess proposal generation.
- `logp` is the natural log of the probability conditional on all 75 legal codes. `short` contains 50 values summarized from 36 short rigid-gear tests. Each of six overlapping groups reports pass fraction, mean delivery with failures zero, completion fraction, normalized reaction, absolute ratio error, phase error in teeth, normalized distance and utility. The two remaining columns give the minimum utility and the league score. The short measurements include failures. Do not infer physical lifetime, wear or manufacturability from them.
- The training model uses the names in [columns.json](provenance/columns.json) in order. Fit any scaling on the training rows alone. The included [linear score](provenance/linear.json) was learned from separate training examples and initializes the short-test readout.

## Provenance

[State and input digests](provenance/observations.json) · [Proposal recipe](provenance/proposals.json) · [Policy training settings](provenance/recipe.json) · [Gear source catalog](provenance/catalog.json) · [Upstream files](provenance/objects.csv) · [Machine parts license](provenance/Diamond_Machine_Parts.LICENSE)

The gears derive from Tom Moore's Diamond Machine Parts. The frozen states come from [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/tree/{{REVISION}}). Review the upstream terms before redistribution.

| Input | SHA-256 |
| --- | --- |
| AtomPile Machines manifest | `{{MACHINES}}` |
| Training states in row order, BF16 | `{{TRAIN}}` |
| Test states in row order, BF16 | `{{TEST}}` |
