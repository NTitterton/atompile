
# AtomPile SFT

This training edition pairs a question about atoms or a request for a machine with a short answer. It contains only supervised training examples. The [edition receipt](provenance/edition.json) records the source tables, per-task and per-source counts, and the parent AtomPile manifest digest `{{PARENT}}`.

{{COUNTS}}

## Use a training pair

Run the example from the parent of the `sft` directory. The configurations included in this copy are listed above.

```python
from datasets import get_dataset_config_names, load_dataset

names = get_dataset_config_names("./sft")
config = "machines" if "machines" in names else names[0]
data = load_dataset("./sft", name=config, split="train", streaming=True)
for row in data.take(3):
    print(row["task"], row["prompt"][0]["content"])
    print(row["completion"][0]["content"])
```

Each `prompt` is a list with one user message. Each `completion` is a list with one assistant message. To train on just the answer, keep those two columns and use a [conversational prompt-completion reader](https://huggingface.co/docs/trl/en/dataset_formats) with the target model’s chat template and [completion loss](https://huggingface.co/docs/trl/en/sft_trainer). Keep leading zeros. Choose a context length that retains the entire menu and the answer. Shuffle within configurations and choose mixture weights explicitly. One pass over all rows heavily favors chemistry.

With the nanoLLM reader installed, `atompile mix ./sft ./mixed --per-task 2048 --seed 1900` writes a shuffled `train.jsonl` and a `selection.json` receipt. The cap applies to each task in each configuration. It samples without replacement in rounds across sources. Small sources can receive a larger share than in the original tables. The three assembly formulations share operating requests whenever included together. The additional `family` and `assembly_key` fields identify the configuration and matched request. Only train on the messages.

## Interpret the labels

- `machines` covers bearings, static gear placement, short drives and editing both rotors. A placement label is a three-digit code selected by a nominal simulation. An assembly label is a five-code program selected by a search teacher. These prompts include the two cut menus, with each surface operation identified by name. The remaining fields control spacing, axial offset and tooth registration. Each code must come from the corresponding field. Space-separated text is a serialization for generative training. The original assembly policy predicts the fields from a shared prompt state.
- `science` uses the aligned question collection. One capital letter identifies the chosen option. Inputs include local geometry, energy comparisons and electronic or vibrational observables. Force labels for ANI-2x use the independent [authors’ release](https://zenodo.org/records/10108942) with matching site indices. Only examples that passed the direction and strength filters remain.
- `local_forces` asks for one of six signed directions in a local frame. Its sites come from a subset of the Cartesian training pool. The two presentations can describe the same atoms. This set excludes ANI-2x.
- `revisions` contains a drive request and one to four earlier proposals. History can include measured outcomes or just the codes already tried. The teacher picks the remaining code with the highest simulated robust utility. Success in an interactive episode depends on the sequence of choices.
- `library` and `powered` present the same 16 complete programs at a given operating point. Return all five codes for the best measured assembly. The first uses prescribed input speed. The second uses steady motor torque with a spring-mounted output. Each prompt identifies the motor and lists the programs. The original model used the same underlying observation and separate structured menus for these two training regimens.

In the first four configurations, `id` is the parent prompt identifier before appending any cut legend. In the last two, compute the SHA-256 digest of the UTF-8 encoding of Python’s `json.dumps([family, request_id])` for the parent `library_prompts` or `powered_prompts` row. Both versions share an operating point. Keep them together when forming splits. The `task`, `source` and `group` fields are metadata. `nanotube` denotes generated bearing geometry. `moore` denotes a simulation built from the credited CAD. There are no play, validation or test targets here. Use the matching parent splits for evaluation. A random split of these rows would separate related structures, variants or histories.

## Limitations and provenance

The data describe simulated designs and computational observations. Even an optimal code on a finite grid can fail a mechanical test. A drive continuation can share a base request with a placement example. The larger collection can contain additional observations of the same composition or site, including a Cartesian view of a force used in local self-play. Do not use this edition to reconstruct the original training exposures or claim independent evaluation on training data.

Preserve [source credits and license identifiers](provenance/catalog.json), the [component notice](provenance/Diamond_Machine_Parts.LICENSE) and the original authors’ citations when using or redistributing derived material. The receipt includes the ANI-2x correction source when present. Review rights for the intended use before publication.
