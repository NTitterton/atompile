# nanoLLM, AtomPile and AtomBench 1.0.0

[Get the files](https://github.com/NTitterton/atompile/releases/tag/v1.0.0) · [AtomPile](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0) · [GPT-OSS adapter](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0) · [AtomBench prompts](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-atombench)

**Start with one machine.** Find Free 92 in the gallery, then change its load. Compare its response with Free 96. A wheel that twists little enough at rest can still lose the mesh as the shafts start. Tests of those two properties have different units and assumptions.

## Choose a download

| Goal | File | Requirements |
| --- | --- | --- |
| Inspect, rotate and export the gears | [gallery.zip](https://github.com/NTitterton/atompile/releases/download/v1.0.0/gallery.zip) | Extract the whole folder, then open `index.html` in a browser |
| Play, grade or compare a recorded model | [atombench.pyz](https://github.com/NTitterton/atompile/releases/download/v1.0.0/atombench.pyz) | Python 3.11–3.13, standard library |
| Read AtomPile or run the simulator | [nanollm-1.0.0-py3-none-any.whl](https://github.com/NTitterton/atompile/releases/download/v1.0.0/nanollm-1.0.0-py3-none-any.whl) | Python 3.11–3.13, dependencies installed by pip, C11 compiler for simulation |
| Reproduce studies or train a policy | [Source](https://github.com/NTitterton/atompile/tree/v1.0.0) | [Separate CPU and GPU environments](../AGENTS.md#checks) and the named study inputs |

Check downloaded files against [SHA256SUMS](https://github.com/NTitterton/atompile/releases/download/v1.0.0/SHA256SUMS). The [Hub registry](../reports/hub-1.0.0.json) records exact commit IDs and manifest hashes. Use [these steps](../site/README.md#build-a-portable-copy) to build the gallery, adding `--revision v1.0.0` for the release links. Follow [the benchmark instructions](atombench.md#start-offline) to build the single-file program.

The [download record](../reports/downloads-1.0.0.json) gives the file sizes, SHA-256 digests and [exact source commit](https://github.com/NTitterton/atompile/commit/ac46e9a78f80c92058af3eb4b41279c9f3621cbe). With all four downloads in one directory, run `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux. Each of the three archives should report `OK`.

## Try the benchmark

```sh
python atombench.pyz show output.000
python atombench.pyz replay base
python atombench.pyz interiors show spiral.000
python atombench.pyz verify
```

The seven [practice events](atombench.md#seven-public-practice-events) have 384 questions. The two [transfer tracks](atombench-transfer.md) add 224 problems. The [prompt dataset](atombench-data.md) has 896 rows because 288 practice questions also run in a second option order. **Only give the entrant the prompt text.** The standalone program includes answer keys, saved players and grades. Its archive is suitable for offline scoring. These problems are public, so later models may have seen them.

## Install the command lines

Run in a new directory containing the downloaded wheel. On Windows, use the environment’s `Scripts` directory in place of `bin`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./nanollm-1.0.0-py3-none-any.whl 'huggingface-hub>=1,<3'
atompile release
atombench verify
nanollm --version
```

To see the prompts and a small placement adapter locally, download two editions and verify them again offline. This first example needs less than 100 MB of files. The 120B base weights are separate.

```sh
atompile release --get atombench nanollm --limit-mb 100
atompile release --verify atombench nanollm
atompile inspect artifacts/snapshots/1.0.0/atombench questions interiors --take 1 --columns id prompt
```

Every command uses the bundled registry. `--get` verifies existing copies and resumes incomplete downloads using a pinned commit. The limit applies to the full size of the selected editions, including any files already present. It defaults to 1,000 MB. Use `--out ROOT` to choose storage on another disk and repeat it for verification. Leave enough space for temporary files. For a few rows, [download selected tables](../RELEASE.md#download-selected-tables) instead.

For a full AtomBench copy, the typed reader accepts a manifest pin. The following loads the pin from the installed package and checks that the four JSON Lines files have the original question order.

```python
from atompile import benchmark_prompts as prompts, distribution
from hashlib import sha256

pin = distribution.inventory()["atombench"]["manifest"]
db = prompts.evidence("artifacts/snapshots/1.0.0/atombench", sha256=pin)
for split in db.counts["questions"]:
    packet = prompts.packet(db, split)
    assert sha256(packet).hexdigest() == prompts.expected(split)
    print(split, len(packet.splitlines()))
```

To connect AtomPile to AtomBench, [learn which tooth to replace](atombench-transfer.md#learn-a-repair-rule-from-one-training-file) from one training table. Compare your 128 choices with the recorded model. This uses a small, separate [research edition](start-repairs.md).

## Make a placement

Replay a recorded choice and compare up to five proposals with the rest of the menu. No other downloads or compiler are needed. Use new output paths on each run.

```sh
nanollm place first --no-xyz
nanollm place five --budget 5 --compare-all --no-xyz
nanollm place mine --opening 440 --no-xyz
```

The recorded first choice, 302, passes 15/36. The best of five, 301, passes 16. No placement clears all 36 conditions in this example. Try another three-digit code and read `conditions.json` to find when the gears fail. With a C11 compiler, drop `--no-xyz` to export the atoms. The [placement guide](training.md#try-the-placement-model) explains the measurements and the separate procedure to [run the 120B model](training.md#make-a-fresh-prediction).

For local GPT-OSS-120B predictions on Linux with CUDA, add `--stream-experts` to a [live placement command](training.md#make-a-fresh-prediction) with `--adapter`. The Spark [reproduced](../reports/placement-stream.json) the five recorded proposals and the exact coordinate file with this option. Plan for 65.28 GB of base files and a fresh read of the expert weights for each prediction.

## Replay the seven adapters

The wheel includes recordings, input requests and small configuration files for 13 [worked examples](training.md#check-the-release-in-a-clean-directory). The following installs the full Machines edition and all seven adapters. The files total about 1.21 GB. Leave additional space for a temporary workspace and the results. Use a C11 compiler and a fresh destination.

```sh
atompile release --get machines nanollm nanollm-assembly nanollm-force nanollm-library nanollm-motor nanollm-revision nanollm-commission --limit-mb 1300
nanollm replay recovered
```

The second command runs offline on CPU. It hashes the snapshots, checks that the saved decisions belong to those weights and prompts, builds private kernels and repeats the checks. It writes `recovered/replay.json` plus coordinates and individual results. Compare your choices with [the installed package replay](../reports/release-replay.json). A successful replay can include a failed gear. Exact coordinates and floating point readings may vary across hosts.

To try only the three placement cases, download `machines nanollm` and use `nanollm replay small --studies placement`. Revision also requires the placement model. If you downloaded to another disk, use `--dataset ROOT/machines --models ROOT`. To make a new prediction, follow [the live workflow](training.md#make-a-fresh-prediction).

## Read the release record

The thirteen tags cover five overlapping AtomPile editions, the separate AtomBench prompts and seven GPT-OSS-120B adapters. The table below counts complete snapshots including their documentation. Sizes use decimal units.

| Name for the command line | Files | Bytes | Hugging Face tag |
| --- | ---: | ---: | --- |
| `atompile` | 5,007 | 42,847,697,766 | [v1.0.0](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0) |
| `atombench` | 10 | 813,752 | [v1.0.0-atombench](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-atombench) |
| `machines` | 130 | 757,921,917 | [v1.0.0-machines](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-machines) |
| `carbon` | 48 | 3,102,159,829 | [v1.0.0-carbon](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-carbon) |
| `sft` | 113 | 280,481,062 | [v1.0.0-sft](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-sft) |
| `preferences` | 35 | 12,917,310 | [v1.0.0-preferences](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-preferences) |
| `nanollm` | 24 | 63,398,898 | [v1.0.0](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0) |
| `nanollm-force` | 20 | 62,939,048 | [v1.0.0-force](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-force) |
| `nanollm-revision` | 20 | 62,973,649 | [v1.0.0-revision](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-revision) |
| `nanollm-assembly` | 20 | 63,071,758 | [v1.0.0-assembly](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-assembly) |
| `nanollm-library` | 22 | 63,045,469 | [v1.0.0-library](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-library) |
| `nanollm-motor` | 22 | 63,070,073 | [v1.0.0-motor](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-motor) |
| `nanollm-commission` | 20 | 74,584,289 | [v1.0.0-commission](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-commission) |

The release reuses the verified training weights and data tables of [the original v1 checkpoint](../RELEASE.md#recover-the-exact-v1-files). The two main release cards now give the 1.0.0 commands. The other tags point to the exact public editions. A work-in-progress notice on a card describes the research. Each entry here has a fixed commit and manifest. The broader collection of [follow-up experiments](../RELEASE.md#download-the-follow-up-experiments) has independent data and evaluation records.

For older studies that explicitly require the original archive checksum, use `scripts/download_v1.py` or `scripts/download_experiments.py`. Original manifest hashes differ from the public versions that carry licenses and updated cards. Keep these installations in their separate default directories. To check tag names, tree sizes, unchanged payload identities, cards and license files without transferring every shard, run `python scripts/release_1_0.py --check-hub` in the checkout. The [audit](../reports/hub-1.0.0-audit.json) records that check. Verifying downloaded copies with `atompile release --verify` hashes the actual files.

## Sending a new gear to Start Players

In the tagged source, `scripts/workshop/try_start.py --live --request` passes the documented `draft` field as an unexpected keyword. Use the [corrected script](../scripts/workshop/try_start.py) from the current branch for a [new 16-tooth gear](launch-repair.md#choose-one-tooth-with-a-trained-player). In a checkout of the original tag, the one-line correction is `request = api.question(obj["draft"], obj["passed"])`. The error occurs before inference. It does not affect saved predictions, benchmark grades or the downloadable packages.

## Scope

The models rank constrained actions. [Placement](training.md#held-out-placement-results) improves the short moving-gear screen while losing to the base model for stationary gears. [Full cycles](motion.md#what-survived-a-full-cycle) narrow the gain. Use the [model guide](training.md) for the base revision, adapter paths and evaluation conditions. The [data guide](data.md) covers source-specific units and label quality. Use the corrected force alignment for new work.

The simulated parts derive from Tom Moore’s Diamond Machine Parts. New code is [MIT](../LICENSE), original data contributions are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and new adapters are [Apache 2.0](../third_party/Apache-2.0.txt). Keep all [component notices](../NOTICE.md) and [attribution](../RELEASE.md#licensing-and-attribution). The measurements do not establish manufacturability or useful life.
