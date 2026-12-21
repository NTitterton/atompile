# AtomPile and nanoLLM v1

[AtomPile on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile) · [GPT-OSS adapters](https://huggingface.co/nicktitterton/nanollm) · [Source code](https://github.com/NTitterton/atompile)

The release contains five dataset editions and seven trained adapters. Choose a **branch** on the Hub for a smaller dataset or specialized adapter. Each branch has its own card, manifest and example or table descriptions. The [v1 audit](reports/snapshots.json) records the exact original files. The [data guide](docs/data.md) explains how they were selected. Experiments after v1 are tracked separately.

| Repository | Revision | Intended use |
| --- | --- | --- |
| [AtomPile](https://huggingface.co/datasets/nicktitterton/atompile) | `main` | 36,028,913 atomistic frames, measurements, questions and machine experiments |
| [Machines](https://huggingface.co/datasets/nicktitterton/atompile/tree/machines) | `machines` | 38,528 requests, structures, simulations and design games |
| [Carbon](https://huggingface.co/datasets/nicktitterton/atompile/tree/carbon) | `carbon` | 2,073,047 structures with aligned site forces |
| [Supervised examples](https://huggingface.co/datasets/nicktitterton/atompile/tree/sft) | `sft` | 2,552,128 worked examples |
| [Preferences](https://huggingface.co/datasets/nicktitterton/atompile/tree/preferences) | `preferences` | 118,171 paired comparisons |
| [nanoLLM](https://huggingface.co/nicktitterton/nanollm) | `main` | Gear and bearing placement, science questions |
| [Force](https://huggingface.co/nicktitterton/nanollm/tree/force) | `force` | Local atomic forces |
| [Revision](https://huggingface.co/nicktitterton/nanollm/tree/revision) | `revision` | Change a mount in response to a trial |
| [Assembly](https://huggingface.co/nicktitterton/nanollm/tree/assembly) | `assembly` | Tooth edits and mounting |
| [Library](https://huggingface.co/nicktitterton/nanollm/tree/library) | `library` | Choose whole programs |
| [Motor](https://huggingface.co/nicktitterton/nanollm/tree/motor) | `motor` | Choose programs under torque |
| [Commission](https://huggingface.co/nicktitterton/nanollm/tree/commission) | `commission` | Adjust the installation of a larger gear pair |

Use a single adapter at a time with [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a). The weights are LoRA updates. You need the original base to generate predictions on new prompts. The offline demos and recorded games work on CPU without those base weights. Results are from simulations. The [main evaluation](docs/training.md#held-out-placement-results) measures restricted choices on the specified tasks.

## Recover the exact v1 files

**Work in progress.** All seven adapters and four smaller editions are available. The full parent is uploading. Run the first command below to see the available archive revisions. The [Hub record](reports/hub-v1.json) pins an archive commit and a public card revision for each completed branch.

```sh
uv sync --frozen --extra hub
. .venv/bin/activate
python scripts/download_v1.py
python scripts/download_v1.py preferences nanollm
atompile verify artifacts/snapshots/v1/preferences --v1
atompile verify artifacts/snapshots/v1/nanollm --v1
```

The two example downloads total about 76 MB. Choose any names printed by the first command, including `machines`, `sft`, `carbon` and `nanollm-motor`. Use `--out` for a different destination. The [downloader](scripts/download_v1.py) needs no credentials. It checks existing snapshots in place and downloads missing ones to a temporary location. Rerun the same command after an interruption. Each directory appears at its final path only after successful verification.

The archived cards originally described a private candidate. Publication added the [licenses](#licensing-and-attribution), navigation and new card checksums without changing weights or data tables. The published terms apply to the original v1 contributions as well. For the byte-exact original files needed by a reproduction script, use the downloader above.

## Stream a few rows first

The public branch names work as Hugging Face revisions. This example reads three comparisons from the Preferences branch, without a local checkout or full download. It requires `datasets`.

```python
from contextlib import closing
from itertools import islice

from datasets import load_dataset

data = load_dataset(
    "nicktitterton/atompile",
    name="assembly",
    revision="preferences",
    split="train",
    streaming=True,
    token=False,
)
with closing(iter(data)) as rows:
    for row in islice(rows, 3):
        print(row["id"])
```

| Revision | Example configuration | Split | What you can inspect |
| --- | --- | --- | --- |
| `preferences` | `assembly` | `train` | Two alternative programs with their measurements |
| `sft` | `machines` | `train` | Design requests and worked completions |
| `machines` | `machine_prompts` | `test` | Held-out design requests |
| `carbon` | `carbon_forces` | `test` | Geometries with aligned force labels |

Names and columns vary across tables. Use `print(row.keys())` after switching configurations. The [full table index](reports/tables.csv) lists the schemas and sizes of all five datasets.

## Verify the published copies

The [Hub checker](scripts/check_hub_v1.py) uses the v1 copies on disk, public repository metadata and small manifest and card downloads. It compares both revisions of each branch, checks each large file's content digest and checks ordinary Git blobs against the local bytes. It rejects any change to a data table or weight file. Use the archive revision for the exact experiment files. The default branch carries the current cards and notices.

```sh
python scripts/check_hub_v1.py preferences nanollm
```

## Licensing and attribution

- **Code** is released under the [MIT license](LICENSE), copyright 2026 Nick Titterton.
- **New AtomPile data** is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), copyright 2026 Nick Titterton. Credit Nick Titterton, AtomPile v1, link to this repository and indicate any changes. The new terms cover original data, annotations and compilation contributions only.
- **New adapter weights** are released under [Apache 2.0](third_party/Apache-2.0.txt), copyright 2026 Nick Titterton. Follow the applicable terms of the base model and retain the notices accompanying each adapter.
- **Upstream material** retains its own terms. Consult the [per-source credits and licenses](sources/catalog.json) and [object revisions](sources/objects.csv). Retain credit and links to each upstream source you use. The catalog identifies 57 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) sources, three [CC0](https://creativecommons.org/publicdomain/zero/1.0/) sources and [Tom Moore’s MIT-licensed CAD files](third_party/Diamond_Machine_Parts.LICENSE). Keep the CAD notice with derived designs. Also credit [Huddleston and colleagues, ANI-2x Release](https://doi.org/10.5281/zenodo.10108942), CC BY 4.0, for the independent correction of atom and force order.
- Processing includes subsetting, unit conversions, atom-order alignment, grouped splits, structural and label checks, derived questions and new simulation results. The [data audit](docs/data.md) describes the differences from the source distributions. No endorsement by source authors is implied.
