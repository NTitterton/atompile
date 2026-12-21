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

**The v1 checkpoint is complete.** The research remains a work in progress. The [Hub record](reports/hub-v1.json) pins an archive commit and a public card revision for every branch. All five datasets and all seven adapters are public.

```sh
uv sync --frozen --extra hub
. .venv/bin/activate
python scripts/download_v1.py
python scripts/download_v1.py preferences nanollm
atompile verify artifacts/snapshots/v1/preferences --v1
atompile verify artifacts/snapshots/v1/nanollm --v1
```

The two example downloads total about 76 MB. Choose any names printed by the first command, including `machines`, `sft`, `carbon` and `nanollm-motor`. Use `--out` for a different destination. The [downloader](scripts/download_v1.py) needs no credentials. It checks existing snapshots in place and downloads missing ones to a temporary location. Rerun the same command after an interruption. Each directory appears at its final path only after successful verification.

Use `python scripts/download_v1.py --all` to recover all 5,469 original files (47.45 GB). Allow extra space for transfer metadata. The main AtomPile dataset alone takes 42.85 GB. The smaller editions overlap it.

The archived cards originally described a private candidate. Publication added the [licenses](#licensing-and-attribution), navigation and new card checksums without changing weights or data tables. The published terms apply to the original v1 contributions as well. For the byte-exact original files needed by a reproduction script, use the downloader above.

## Stream a few rows first

This example reads three comparisons from Preferences without a checkout, a token or a full download. It needs `huggingface_hub` and `pyarrow`. The single batch avoids a shutdown problem seen on macOS with PyArrow 25 when stopping a `datasets` stream early.

```python
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

path = "datasets/nicktitterton/atompile/data/assembly/train/assembly-0000.parquet"
fs = HfFileSystem(token=False)
with fs.open(path, "rb", revision="preferences") as f, pq.ParquetFile(f) as table:
    rows = next(table.iter_batches(batch_size=3, use_threads=False))
    for row in rows.to_pylist():
        print(row["id"])
```

For a full stream, pass the branch name as the revision and the table as the configuration to `datasets`. A consumer can iterate through `data` one row at a time.

```python
from datasets import load_dataset

data = load_dataset(
    "nicktitterton/atompile",
    name="assembly",
    revision="preferences",
    split="train",
    streaming=True,
    token=False,
)
```

| Revision | Example configuration | Split | What you can inspect |
| --- | --- | --- | --- |
| `preferences` | `assembly` | `train` | Two alternative programs with their measurements |
| `sft` | `machines` | `train` | Design requests and worked completions |
| `machines` | `machine_prompts` | `test` | Held-out design requests |
| `carbon` | `carbon_forces` | `test` | Geometries with aligned force labels |
| `main` | `tasks_aligned` | `test` | Science questions with corrected atomic order |

Names and columns vary across tables. Use `print(data.column_names)` after switching configurations. The [full table index](reports/tables.csv) lists the schemas and sizes of all five datasets.

The [sample reader](scripts/sample_v1.py) checks three rows per edition against the original Parquet files. It uses pinned public revisions and requires no login. With the Hub dependencies installed, run the following commands from this checkout. The last command uses the on-disk copy from the recovery example above.

```sh
python scripts/sample_v1.py preferences --jsonl
python scripts/sample_v1.py
python scripts/sample_v1.py preferences --root artifacts/snapshots/v1
```

The sample checks every field in the selected rows. Use the full verification below to cover the remaining files.

## Verify the published copies

The [public audit](reports/hub-verification.json) covers all 12 branches. The [Hub checker](scripts/check_hub_v1.py) uses the v1 copies on disk, public repository metadata and small manifest and card downloads. It compares both revisions of each branch, checks each large file's content digest and checks ordinary Git blobs against the local bytes. It rejects any change to a data table or weight file. Use the archive revision for the exact experiment files. The default branch carries the current cards and notices.

```sh
python scripts/check_hub_v1.py preferences nanollm
```

## Licensing and attribution

- **Code** is released under the [MIT license](LICENSE), copyright 2026 Nick Titterton.
- **New AtomPile data** is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), copyright 2026 Nick Titterton. Credit Nick Titterton, AtomPile v1, link to this repository and indicate any changes. The new terms cover original data, annotations and compilation contributions only.
- **New adapter weights** are released under [Apache 2.0](third_party/Apache-2.0.txt), copyright 2026 Nick Titterton. Follow the applicable terms of the base model and retain the notices accompanying each adapter.
- **Upstream material** retains its own terms. Consult the [per-source credits and licenses](sources/catalog.json) and [object revisions](sources/objects.csv). Retain credit and links to each upstream source you use. The catalog identifies 57 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) sources, three [CC0](https://creativecommons.org/publicdomain/zero/1.0/) sources and [Tom Moore’s MIT-licensed CAD files](third_party/Diamond_Machine_Parts.LICENSE). Keep the CAD notice with derived designs. Also credit [Huddleston and colleagues, ANI-2x Release](https://doi.org/10.5281/zenodo.10108942), CC BY 4.0, for the independent correction of atom and force order.
- Processing includes subsetting, unit conversions, atom-order alignment, grouped splits, structural and label checks, derived questions and new simulation results. The [data audit](docs/data.md) describes the differences from the source distributions. No endorsement by source authors is implied.
