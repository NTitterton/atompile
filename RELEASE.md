# AtomPile, nanoLLM and AtomBench

Start with [**version 1.0.0**](docs/release-1.0.md) for the standalone gallery, the benchmark, the Python wheel and the [13 tagged editions](docs/release-1.0.md#read-the-release-record). The [AtomBench questions](docs/atombench-data.md) are separate from the answer keys. Use `atompile release` from the wheel to select exact versions.

## How much space do I need?

| Goal | Payload |
| --- | ---: |
| Ask all tagged AtomBench questions | 814 kB |
| Download one tagged GPT-OSS-120B adapter | 63–75 MB |
| Keep all seven tagged adapters | 453 MB |
| Keep the main AtomPile edition | 42.85 GB |
| Restore all 13 tagged downloads as separate folders | 47.46 GB |
| Rebuild from [original source files](docs/data.md#reproduce-the-audited-subset) | 2.27 TB for inputs alone |

[Choose original files by size](docs/data.md#choose-original-files-by-size) to rebuild a subset. The [offline picker](examples/data/inputs.html) lets you compare raw file sizes, frame counts and source credits and save a list for `atompile fetch`.

The adapters share a [base model](docs/training.md#make-a-fresh-prediction). Its weights, the training cache and any space needed for a new build are separate. Several smaller data editions include records from the main edition. The table gives decimal sizes for each goal independently. Allow room for temporary files and filesystem overhead.

To see current totals, run these commands in a checkout with the [reader installed](docs/data.md#install-just-the-reader). The first two work offline. The third checks current branch and tag revisions through two public Hugging Face requests.

```sh
python scripts/edition_sizes.py
python scripts/edition_sizes.py --json
python scripts/edition_sizes.py --check-hub
```

The [counter](scripts/edition_sizes.py) checks each registry against its audit. It reports the size of every complete public edition including its notices. The older reproducibility archives can differ slightly in size. A branch can hold several adapters. The tag and branch totals overlap, and neither measures the hosting provider’s storage use. To verify file contents on disk, use the download checks below.

## Original v1 checkpoint

[AtomPile on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile) · [GPT-OSS adapters](https://huggingface.co/nicktitterton/nanollm) · [Source code](https://github.com/NTitterton/atompile)

The original checkpoint contains five dataset editions and seven trained adapters. Choose a **branch** on the Hub for a smaller dataset or specialized adapter. Each branch has its own card, manifest and example or table descriptions. The [v1 audit](reports/snapshots.json) records the exact original files. The [data guide](docs/data.md) explains how they were selected. See [the additional datasets and adapters](#download-the-follow-up-experiments) for experiments after v1.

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

## Download selected tables

Use the [table guide](examples/data/tables.html) or [search offline](docs/data.md#find-a-table-before-downloading) with `atompile find --field forces_ev_a`. Both show the whole-shard download size for a row range.

For the gear experiments, **41.59 MB** covers all 100 rotor records across the three parts tables, 5,120 reference reducer trials, their selection and grading records, both manifests, the data license and source notices. Some rotor shapes appear in several tables. Use an [installed reader and Hub client](docs/data.md#install-just-the-reader) or the checkout with the Hub extra.

```sh
atompile download --rotors
atompile download --rotors --verify
atompile inspect artifacts/tables/atompile reducer_motion test
atompile reducer artifacts/tables/atompile artifacts/reduction.html
```

The final command checks the reference motions and writes an offline viewer. Use this same download for the [free idler](docs/free-idler.md) and [two-direction game](docs/bidirectional.md#reproduce). Both accept a partial snapshot when checking contacts.

For other data, select a configuration and split. This example reads seven training questions across a file boundary. It transfers two whole Parquet files with 50,000 rows in total. A fresh download including metadata takes 10.32 MB.

```sh
atompile download --table tasks_aligned train --offset 24997 --take 7 --plan
atompile download --table tasks_aligned train --offset 24997 --take 7
atompile inspect artifacts/tables/atompile tasks_aligned train --offset 24997 --take 7 --columns source task prompt
```

- To select another dataset, supply its folder name before `--table`. For example, `atompile download machines --table machine_prompts test`. When selecting complete splits, repeat `--table CONFIG SPLIT` for each.
- `--plan` retrieves just the pinned manifests and lists the files and remaining bytes. The default transfer limit is 100 MB per invocation after the manifests. Use `--limit-mb` to change it. Rerunning a selection adds missing files and checks the originals. `--verify` uses only local files.
- The [downloader](src/atompile/tables.py) keeps partial copies under `artifacts/tables/`. Use `--out` to change that parent directory. Keep complete editions separate. The original manifest lists every table in the edition even when only a few files are present. `HUB-MANIFEST.json` pins the published notice. All requested data files must match **both** manifests. The [original checkout script](scripts/download_tables.py) uses the same verifier while building the guide for a new release.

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

## Download the follow-up experiments

The [supplements](docs/data.md#what-came-after-v1) have separate WIP branches and an [independent registry](reports/hub-experiments.json). Their inputs overlap v1. The language adapters share a GPT-OSS base. The geometry and control policies have separate readers.

| Dataset branch | What to use it for |
| --- | --- |
| [robust](https://huggingface.co/datasets/nicktitterton/atompile/tree/robust) | 14,008 placement problems, including grids that have no solution |
| [robust-cycles](https://huggingface.co/datasets/nicktitterton/atompile/tree/robust-cycles) | Follow two teachers over a full cycle on 1,414 training requests |
| [cycle-inputs](https://huggingface.co/datasets/nicktitterton/atompile/tree/cycle-inputs) | Use saved GPT-OSS states and short tests of five proposals on a CPU |
| [cycle-play](https://huggingface.co/datasets/nicktitterton/atompile/tree/cycle-play) | Train a five-way selector on 4,800 games with full-cycle outcomes |
| [full-turns](https://huggingface.co/datasets/nicktitterton/atompile/tree/full-turns) | Train on [all 75 positions](docs/full-turns.md) with short measurements and four complete-cycle conditions for each |
| [bevel](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel) | Play the [bearing game](docs/bevel.md#play-the-bearing-game) on 2,592 designs and [check the motor](docs/bevel-motor.md#which-builds-worked-under-finite-torque) under finite torque |
| [bevel-control](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-control) | Tune a [motor with a hard torque limit](docs/bevel-control.md#what-did-the-smaller-motor-deliver) using 7,296 launches, 4.27 MB |
| [bevel-forces](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-forces) | Compare [four neural force fields and fragment derivatives](docs/bevel-forces.md#read-the-paired-force-fields) on the same atoms, 536 MB |
| [bevel-restart](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-restart) | [Replay both force laws for 10 fs](docs/bevel-launch.md#how-to-read-the-alternative-forces) and inspect differences in charge and work. Neural continuations are diagnostics |
| [bevel-launch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-launch) | Follow [end and tooth speeds](docs/bevel-launch.md#when-does-the-shaft-end-turn-backward) during a quarter pitch of flexible motion, 1.34 GB |
| [bevel-flex](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-flex) | Recover [AIREBO forces](docs/bevel-flex.md#did-the-selected-mounting-reduce-the-force-after-relaxation) before and after relaxation, 519 MB |
| [edited-fields](https://huggingface.co/datasets/nicktitterton/atompile/tree/edited-fields) | Compare 14 [edits to two rotors](docs/joint-design.md#read-the-edited-atom-positions) against the intact pair at 9,172,800 poses each, 3.86 GB |
| [rivals](https://huggingface.co/datasets/nicktitterton/atompile/tree/rivals) | [Read each proposed repair](docs/rivals.md#read-and-replay-the-release) or replay all twelve training histories |
| [repair-episodes](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-episodes) | [Trace short episodes](docs/repair-training.md#reconstruct-the-two-round-games), merge with Repairs or compare 288 two-edit sessions |
| [edit-credit](https://huggingface.co/datasets/nicktitterton/atompile/tree/edit-credit) | [Study edit labels and preferences](docs/repair-credit.md#replay-the-released-comparisons) and compare five policies with and without simulator feedback |
| [repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) | [Analyze each edit](docs/repair-training.md#replay-the-data-without-a-gpu) from GPT-OSS self-play and replay the two-step comparison on unfamiliar installations |
| [joint-design](https://huggingface.co/datasets/nicktitterton/atompile/tree/joint-design) | Use [measured payoffs](docs/joint-design.md#play-the-joint-design-game) for edited gears and 2,576 test decisions, 10.69 MB |
| [static-load](https://huggingface.co/datasets/nicktitterton/atompile/tree/static-load) | 363 signed trials with structures, forces, torque and numerical checks. Includes a diagnostic pilot. |
| [fixed-gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) | [Build the trained machine](docs/permanent.md#reuse-all-nine-requests) or download 2.2 MB to reproduce the paired energy comparisons |
| [designer-control](https://huggingface.co/datasets/nicktitterton/atompile/tree/designer-control) | [Compare updating, frozen and mutation-based searches](docs/controls.md#compare-the-designs-from-the-public-tables) from the 120B experiments |
| [bevel-pitch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-pitch) | Compare instantaneous and averaged feedback over the time allowed for one tooth to pass |
| [mounting-changes](https://huggingface.co/datasets/nicktitterton/atompile/tree/mounting-changes) | [Separate three mounting changes](docs/mounting-changes.md#when-did-each-change-help) with the six new combinations and the two Fixed Gears endpoints |
| [gear-balance](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-balance) | 128 stationary tests of the permanent gears, positions, force vectors and 49 more relaxations with links to the parents |
| [bevel-open-loop](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-open-loop) | [Exchange torque commands between timesteps](docs/bevel-open-loop.md#what-happened-when-we-exchanged-commands) or hold the initial torque for 36 ps |
| [fixed-torque](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-torque) | 2,976 constant-torque starts, drive and brake work, both shaft angles and speeds, contact forces and timing checks |
| [motor-league](https://huggingface.co/datasets/nicktitterton/atompile/tree/motor-league) | [Replay training](docs/motor-league.md#build-offline-examples-for-the-same-game) and check 288 single-edit predictions, their measured outcomes and [reassigned repairs](docs/motor-league.md#did-the-editor-match-repairs-to-installations) |
| [two-drives](https://huggingface.co/datasets/nicktitterton/atompile/tree/two-drives) | [Compare the two drives](docs/two-drives.md#did-the-additional-tooth-choices-help), inspect 111,104 launches or [play a simultaneous game](docs/two-drives.md#play-against-an-installation-tester) |
| [shims](https://huggingface.co/datasets/nicktitterton/atompile/tree/shims) | [Compare six mountings](docs/shims.md#did-self-play-improve-the-mounting) on 95,376 starts or [challenge a designer](docs/shims.md#play-a-simultaneous-game) without a GPU |
| [mounting-repeats](https://huggingface.co/datasets/nicktitterton/atompile/tree/mounting-repeats) | [Check mounting stability](docs/mounting-repeats.md#what-changed-at-a-smaller-step) at 20, 5, 2.5 and 1.25 fs. All 128 installations are from Shims training |
| [rebuild](https://huggingface.co/datasets/nicktitterton/atompile/tree/rebuild) | [Try one repair](docs/rebuild.md#try-the-repair-on-another-installation) or compare eight starts before and after changing the teeth and the mounting |
| [gear-bodies](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-bodies) | [Rebuild a hollow gear](docs/gear-bodies.md#reconstruct-a-shape) and compare mass, stiffness and two drives at five loads |
| [sectors](https://huggingface.co/datasets/nicktitterton/atompile/tree/sectors) | [Choose an exchange of carbon chains](docs/sectors.md#play-one-training-game) and look for the weakest of eight sectors |
| [elastic-gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/elastic-gears) | [Recover an atom’s force](docs/elastic-gears.md#read-one-complete-trial) in an isolated gear under load, including incomplete trials |
| [edit-ranking](https://huggingface.co/datasets/nicktitterton/atompile/tree/edit-ranking) | [Compare three ways to choose an edit](docs/ranking-tables.md) under two sets of angular loads |
| [whole-pattern](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern) | [Score a pattern](docs/pattern-tables.md#try-a-round) against eight signed loads on the stationary search grid |
| [rim-responses](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-responses) | [Follow each atom through a release](docs/rim-responses.md#read-one-release) or recover the spring-guided search and the eight local tests |
| [tooth-combinations](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-combinations) | [Combine the best individual edits](docs/combination-tables.md#score-a-population-on-a-cpu) or score a new drawing at an existing installation |
| [one-tooth](https://huggingface.co/datasets/nicktitterton/atompile/tree/one-tooth) | [Play one request](docs/repair-tables.md#play-one-request) using the measurement table alone or grade all repair policies |
| [fixed-rim](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-rim) | [Swap two teeth](docs/fixed-tables.md#make-a-two-tooth-move) and compare the worst cost of the same design across settings |
| [pair-trial](https://huggingface.co/datasets/nicktitterton/atompile/tree/pair-trial) | [Choose one pair](docs/pair-tables.md#propose-a-change) for an additional measurement and evaluate the choice |
| [rim-histories](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-histories) | [Follow one push](docs/rim-histories.md#follow-one-push) through its release and a second push in reverse |
| [rim-angles](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-angles) | [Inspect gear torque](docs/angle-transfer.md#try-a-different-set-of-angles) between the samples used to choose the design |
| [rim-limits](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-limits) | [Find the lightest gear](docs/rim-limits.md#find-the-lightest-working-shape) meeting the deflection and return limits |
| [loaded-mesh](https://huggingface.co/datasets/nicktitterton/atompile/tree/loaded-mesh) | [Read a loaded pair](docs/loaded-mesh.md#read-an-atomic-state) and compare tooth patterns after both gears deform |
| [gear-rims](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-rims) | [Build a rim](docs/gear-rims.md#from-the-released-tables) from atomic coordinates and replay the size and tooth comparisons |
| [machine-practice](https://huggingface.co/datasets/nicktitterton/atompile/tree/machine-practice) | [Download just the prompts](docs/practice-tables.md#download-only-the-questions) before checking your answers or reading model predictions |
| [tooth-directions](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-directions) | [Choose a tooth pattern](docs/reversible-teeth.md#choose-your-own-mix) for any share of positive loads |
| [rim-signals](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-signals) | [Infer the sign of a torque](docs/rim-signals.md#guess-the-sign) from motion and inspect simultaneous static loads |
| [balanced-gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-gears) | [Compare gears](docs/balanced-gears.md#how-to-compare-teeth-at-fixed-interior) with the same interior and different teeth |
| [trimmed-gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/trimmed-gears) | [Reconstruct each cut](docs/trimmed-gears.md#recover-the-chain-choices) and check twelve gears for deflection and recovery |
| [tooth-launches](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-launches) | [Compare the same start on two gears](docs/tooth-launches.md#compare-an-opening) and audit the choice of teeth |
| [load-feedback](https://huggingface.co/datasets/nicktitterton/atompile/tree/load-feedback) | [Name the two hardest loads](docs/feedback-tables.md#compare-the-prompts) before trying one more pair of cuts |
| [exchange-loads](https://huggingface.co/datasets/nicktitterton/atompile/tree/exchange-loads) | [Recover loaded atoms](docs/flexible-exchange.md#read-a-gear-before-and-after-an-edit) before and after a constant-mass edit |
| [gear-recovery](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-recovery) | [Trace an edit and its return](docs/gear-recovery.md#inspect-the-proposed-repair) before and after a torque pulse |
| [repeated-loads](https://huggingface.co/datasets/nicktitterton/atompile/tree/repeated-loads) | [Inspect the local and cumulative drift](docs/repeated-loads.md#follow-a-release) at each push |
| [repair-cycles](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-cycles) | Check if [four carbon exchanges](docs/repair-cycles.md#track-the-repaired-rim) recover after repeated loading |
| [gear-service](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-service) | [Test a mass budget](docs/gear-service.md#find-a-gear-under-a-mass-limit) on the same drawings under two kinds of load |
| [open-exchange](https://huggingface.co/datasets/nicktitterton/atompile/tree/open-exchange) | [Play a carbon exchange](docs/exchange-tables.md#play-on-cpu) using measured spring responses or reconstruct the resulting gear |
| [atombench](https://huggingface.co/datasets/nicktitterton/atompile/tree/atombench) | Take [all three AtomBench tracks](docs/atombench-data.md) with prompts isolated from the keys |
| [trim-repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/trim-repairs) | Trace [one constant-mass repair](docs/trim-repairs.md#compare-the-five-methods) through eight signed loads and releases |
| [start-repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs) | [Play a one-tooth repair game](docs/start-repairs.md#try-an-edit) and compare finer estimates and direct launches |
| [neighbor-repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/neighbor-repairs) | [Measure the net gain of a tooth change](docs/neighbor-repairs.md#play-a-recorded-repair) and compare the direct subset |
| [peak-contacts](https://huggingface.co/datasets/nicktitterton/atompile/tree/peak-contacts) | [Locate the atom that moved farthest](docs/peak-contacts.md#where-did-the-gear-flex) when two gears flexed |
| [repair-paths](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-paths) | [Read a proposal in context](docs/three-repairs.md#follow-a-repair-path) and replay the installed drawings |
| [prepared-contacts](https://huggingface.co/datasets/nicktitterton/atompile/tree/prepared-contacts) | [Track atoms through two preparations](docs/contact-preparation.md#follow-the-same-sites-on-both-paths) at identical shaft angles |
| [preserve-repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/preserve-repairs) | [Keep every working start on 2,048 drafts](docs/protected-starts.md#keep-the-good-starts) |
| [event-prompts](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-prompts) | [Try nine AtomBench events without answer keys](docs/atombench-data.md#nine-more-tasks) |
| [support-repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/support-repairs) | [Compare 34,319 path programs and the paired repair choices](docs/paired-supports.md#rebuild-the-repaired-gears) |
| [bridge-search](https://huggingface.co/datasets/nicktitterton/atompile/tree/bridge-search) | [Explore 2,424,022 programs for lighter carbon gears](docs/two-bridges.md#explore-the-two-bridge-designs) |
| [carbon-lineages](https://huggingface.co/datasets/nicktitterton/atompile/tree/carbon-lineages) | [Follow the carbon exchanges through 12 generations and test the nominees](docs/evolving-paths.md#retrace-an-exchange) |
| [balanced-cuts](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-cuts) | [Compare 207 balanced gears at four matched masses](docs/all-cuts.md#play-a-search-budget) |
| [gear-inspections](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-inspections) | [Challenge one gear edit at a specific launch](docs/one-inspection.md#inspect-a-gear-from-tables) |
| [shaft-trials](https://huggingface.co/datasets/nicktitterton/atompile/tree/shaft-trials) | [Compare four atomistic drawings under one brake](docs/common-drive.md#reuse-the-matched-starts) |
| [light-machines](https://huggingface.co/datasets/nicktitterton/atompile/tree/light-machines) | [Compare signed static tests on 126 light gears with 224 matched starts on seven assemblies](docs/light-drive.md#rebuild-all-126-gears) |
| [torque-levels](https://huggingface.co/datasets/nicktitterton/atompile/tree/torque-levels) | [Check 320 signed torque paths at a fixed mass, including a shifted initial condition](docs/tested-torque.md#compare-the-torque-levels) |
| [split-gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-gears) | [Trace 4760 split wheel visits and compare torque, recovery and feedback motion](docs/split-paths.md#rebuild-a-split-wheel) |
| [brake-tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/brake-tolerance) | [Compare 10,240 direct launches on eight equal-mass wheels across five brake settings](docs/cold-loads.md#replay-all-eight-wheels) |
| [event-results](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-results) | [Compare constrained model decisions on nine events](docs/direct-events.md#compare-single-answers) |
| [split-tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-tolerance) | [Test the same 32 cold starts at three shaft spacings with two carbon support patterns](docs/split-mount.md#replay-a-drive-at-three-spacings) |
| [contact-checks](https://huggingface.co/datasets/nicktitterton/atompile/tree/contact-checks) | [Trace 4,998 matched launches to atom pairs, changes in step size and every raw motor measurement](docs/contact-checks.md#read-a-matched-launch) |
| [five-brakes](https://huggingface.co/datasets/nicktitterton/atompile/tree/five-brakes) | [Choose two cuts under five brake settings and replay the direct measurements](docs/five-brake-design.md#try-a-two-cut-game) |
| [second-gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/second-gears) | [Compare the model votes with signed loads on lighter carbon wheels and replay two complete drives](docs/second-split.md#recover-a-second-split) |
| [fine-brakes](https://huggingface.co/datasets/nicktitterton/atompile/tree/fine-brakes) | [Inspect 2,221 gears at three field settings and compare five of them under direct contact](docs/fine-cuts.md#compare-an-individual-start) |
| [gap-repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/gap-repairs) | [Rebuild 243 repairs and compare the signed load tests for all 31 ways to fill a two-carbon gap](docs/two-atoms.md#inspect-a-repaired-gear) |
| [cut-permutations](https://huggingface.co/datasets/nicktitterton/atompile/tree/cut-permutations) | [Compare the same gear and five loads under three lists of possible edits](docs/shuffled-cuts.md#play-a-shuffled-game) |
| [triple-starts](https://huggingface.co/datasets/nicktitterton/atompile/tree/triple-starts) | [Compare 1,536 pass or fail predictions with the closest atom pairs on 512 new gears](docs/three-neighbors.md#read-the-forecast-tables) |
| [tooth-subsets](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-subsets) | [Compare every subset of six changes and account for the effect of each tooth in 720 edit orders](docs/restore-symmetry.md#trace-an-edit-in-atompile) |
| [rim-replays](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-replays) | [Replay 7,680 blind edits, rescore the 120 whole rims per method and audit the two direct selections](docs/rim-replays.md#replay-a-wheel) |
| [held-shapes](https://huggingface.co/datasets/nicktitterton/atompile/tree/held-shapes) | [Check signed torque, positions and forces on the selected gear rims and reconstruct each matched test](docs/held-shapes.md#read-a-loaded-gear) |
| [shaft-windows](https://huggingface.co/datasets/nicktitterton/atompile/tree/shaft-windows) | [Inspect the same signed starts under three timing settings at seven shaft spacings on the split wheel and its parent](docs/mount-window.md#inspect-an-opening-across-spacings) |
| [released-shapes](https://huggingface.co/datasets/nicktitterton/atompile/tree/released-shapes) | [Compare an isolated rotor with the same atoms after contact and release, including all three starting poses](docs/released-shapes.md#compare-a-release) |
| [startup-readings](https://huggingface.co/datasets/nicktitterton/atompile/tree/startup-readings) | [Try six speed readings](docs/sparse-feedback.md#follow-a-command-from-speed-to-work) and check the next torque |
| [screens](https://huggingface.co/datasets/nicktitterton/atompile/tree/screens) | Inspect contact fields and approximate motions for ten gear pairs, 7.56 MB |
| [cold-starts](https://huggingface.co/datasets/nicktitterton/atompile/tree/cold-starts) | Compare [4:1 drives](docs/bidirectional.md#could-the-same-drive-start-in-either-direction) on paired launches from rest, 4.84 MB |
| [governor](https://huggingface.co/datasets/nicktitterton/atompile/tree/governor) | Replay 691,200 feedback decisions or [try new ones](docs/starting-speed.md#try-a-new-controller) on a 198,230-site drive |
| [contact-training](https://huggingface.co/datasets/nicktitterton/atompile/tree/contact-training) | Train on 2,141 local force questions near selected hydrocarbon contacts |
| [moving-contacts](https://huggingface.co/datasets/nicktitterton/atompile/tree/moving-contacts) | Inspect force estimates for the same fragments during motion |
| [matched](https://huggingface.co/datasets/nicktitterton/atompile/tree/matched) | Compare questions with the same element patterns and different correct answers |

The [rival-policies branch](https://huggingface.co/nicktitterton/nanollm/tree/rival-policies) contains the CPU designers and testers. Use a [fixed load and speed](docs/rivals.md#stress-a-transmission-at-a-fixed-duty) to challenge your own installation. To train a language model on the game, [export just the worked repairs and preferences](docs/rivals.md#train-on-changes-that-worked-as-written) from Rivals.

[Rebuild Players](https://huggingface.co/nicktitterton/nanollm/tree/rebuild-players) contains 12 GPT-OSS-120B adapters for a [second try at an installation](docs/rebuild.md#how-to-run-the-trained-player). The designer sees eight measured starts on a draft and can change both the mounting and the tooth cuts. The opponent chooses a difficult start. The first self-play designer is at the root.

[Sector Players](https://huggingface.co/nicktitterton/nanollm/tree/sector-players) contains 12 GPT-OSS-120B adapters for [moving material at fixed mass](docs/sectors.md#what-goes-in-a-checkpoint). The designer chooses an exchange of carbon chains. The tester chooses a sector to load. Use each with the prompts from its own branch.

[Ranking Players](https://huggingface.co/nicktitterton/nanollm/tree/ranking-players) contains 24 GPT-OSS-120B adapters to [score six individual edits](docs/edit-ranking.md#what-will-a-model-release-contain). Half of them see two counts of better alternatives. To reproduce all three presentations also use the original Sector Players.

[Pattern Players](https://huggingface.co/nicktitterton/nanollm/tree/pattern-players) contains 12 GPT-OSS-120B adapters to [choose sixteen teeth or test a design](docs/pattern-tables.md#run-a-designer). The test uses four shaft offsets. Each player sees the placement and load range before answering.

[Pair Designers](https://huggingface.co/nicktitterton/nanollm/tree/pair-designers) contains twelve GPT-OSS-120B adapters to [choose one of 432 trials or a signed load](docs/pair-tables.md#run-a-designer).

[Feedback Designers](https://huggingface.co/nicktitterton/nanollm/tree/feedback-designers) contains twelve GPT-OSS-120B adapters to [compare the two prompts for one trial](docs/feedback-tables.md#run-a-designer).

[Exchange Players](https://huggingface.co/nicktitterton/nanollm/tree/exchange-players) contains twelve GPT-OSS-120B adapters to [choose a carbon exchange or push on a sector](docs/open-exchange.md#try-an-exchange-player).

[Chain Players](https://huggingface.co/nicktitterton/nanollm/tree/chain-players) contains 24 adapters that rate each candidate chain independently. [Choose a transfer](docs/single-chains.md#choose-two-chains-on-a-cpu) or use the included dictionary to combine familiar codes on another gear.

[Reply Designers](https://huggingface.co/nicktitterton/nanollm/tree/reply-designers) contains twelve GPT-OSS-120B adapters from the [comparison with an exact opponent](docs/best-reply.md#try-a-best-reply-designer). Each chooses one more trial, given the plain or load-aware prompt.

[Bounded Players](https://huggingface.co/nicktitterton/nanollm/tree/bounded-players) contains 12 adapters that apply a limited correction to a physical prior or propose a test load. [Choose a transfer](docs/bounded-chains.md#try-the-bounded-designer) or use the included dictionary to combine familiar codes on another gear.

[Start Players](https://huggingface.co/nicktitterton/nanollm/tree/start-players) contains 12 adapters for choosing a single tooth repair or challenging a type of start. [Try a repair](docs/launch-repair.md#choose-one-tooth-with-a-trained-player) with a saved example or an unseen pass mask.

[Neighbor Players](https://huggingface.co/nicktitterton/nanollm/tree/neighbor-players) contains 12 adapters to [modify a local repair estimate](docs/neighbor-repairs.md#try-the-corrected-designer) or challenge the designer on a type of launch.

[Preserve Players](https://huggingface.co/nicktitterton/nanollm/tree/preserve-players) includes 15 GPT-OSS-120B adapters that [propose one tooth edit or try to catch a regression](docs/protected-starts.md#try-the-preserve-designer) on the 2,048 Preserve drafts.

[Support Players](https://huggingface.co/nicktitterton/nanollm/tree/support-players) includes eighteen GPT-OSS-120B adapters to [select a support and predict the weakest loading direction](docs/paired-supports.md#try-the-support-players) for a cut gear.

[Bridge Players](https://huggingface.co/nicktitterton/nanollm/tree/bridge-players) contains eighteen GPT-OSS-120B adapters to [choose a program and predict the weakest diameter](docs/two-bridges.md#use-the-bridge-players) from the measurements of individual and paired edits.

[Sign Players](https://huggingface.co/nicktitterton/nanollm/tree/sign-players) has 18 GPT-OSS-120B adapters to [forecast eight loads or choose a sign for inspection](docs/eight-signs.md#try-the-sign-players).

[Inspection Players](https://huggingface.co/nicktitterton/nanollm/tree/inspection-players) contains 18 GPT-OSS-120B adapters that [choose a single edit or inspect one previous pass](docs/one-inspection.md#try-the-inspection-players) to find regressions.

[Brake Players](https://huggingface.co/nicktitterton/nanollm/tree/brake-players) contains eighteen GPT-OSS-120B adapters to [fill two teeth on a wheel and look for a better pair at one opening](docs/brake-players.md#ask-the-players-about-a-wheel).

[Shuffled Players](https://huggingface.co/nicktitterton/nanollm/tree/shuffled-players) contains eighteen adapters trained with independent action lists and the original eighteen for [side-by-side comparisons](docs/shuffled-cuts.md#try-the-shuffled-players).

[Separate Players](https://huggingface.co/nicktitterton/nanollm/tree/separate-players) scores individual edit and opening pairs with [independent attention](docs/separate-cuts.md#try-the-separate-players). Compare the same drawing in four orders.

[Centered Players](https://huggingface.co/nicktitterton/nanollm/tree/centered-players) contains 12 adapters to [choose among the remaining edits](docs/three-repairs.md#try-a-centered-designer) or challenge the designer on a type of launch.

[Combination Players](https://huggingface.co/nicktitterton/nanollm/tree/combination-players) includes 24 GPT-OSS-120B adapters to [choose all 16 cuts or a load](docs/tooth-combinations.md#recover-one-designers-move). The two prompts name each cut by physical shape or by its rank in individual tests.

[Tooth Repairers](https://huggingface.co/nicktitterton/nanollm/tree/tooth-repairers) includes 24 GPT-OSS-120B adapters for [one revision and its opposing load](docs/repair-tables.md#run-one-designer). Guided players start with an estimate based on the 49 measurements. Both experiments use the same gears, placements and test questions.

[Shim Players](https://huggingface.co/nicktitterton/nanollm/tree/shim-players) contains 12 GPT-OSS-120B adapters, about 22 MB including training records. Three seeds have four policies each. The default chooses a mounting after self-play. The tester selects one of eight starts. [Use a recorded choice, run a new prediction](docs/shims.md#pick-a-mounting-with-a-trained-adapter) or [check the fixed training rule](docs/shims.md#choose-a-mounting-for-a-new-installation).

[Drive Selector](https://huggingface.co/nicktitterton/nanollm/tree/drive-selector) includes three GPT-OSS-120B adapters and their training records, about 5.16 MB in all. The default is self-play. Load the supervised or uniform-tester weights separately for comparisons. [Replay the predictions on CPU](docs/drive-selector.md#replay-the-selector-without-a-model) or [run a new menu on a GPU](docs/drive-selector.md#try-the-selector).

[Motor Repair](https://huggingface.co/nicktitterton/nanollm/tree/motor-repair) contains a 59 MB GPT-OSS-120B adapter trained with both gears free to accelerate. Use [the checked loader](docs/motor-league.md#get-the-released-motor-adapter) or [replay its action on CPU](docs/motor-league.md#try-the-same-edit-on-two-installations). A fixed pair of cuts came close to the trained model on the fine repair test. Motor League has 30,488 measurement rows, of which 636 repeat earlier starts to support comparisons across installations.

The [repair-reset branch](https://huggingface.co/nicktitterton/nanollm/tree/repair-reset) contains the GPT-OSS-120B adapter from [short self-play episodes](docs/repair-training.md#use-the-model-trained-with-resets). Start with its own `example.json` and `--policy reset`. [Repair Episodes](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-episodes) and Repairs share two training rounds. See [which examples can be combined](docs/data.md#which-repair-examples-can-be-combined).

The [repair-credit branch](https://huggingface.co/nicktitterton/nanollm/tree/repair-credit) contains three alternative GPT-OSS-120B adapters. [Load Gain, Random or Preference](docs/repair-credit.md#export-one-adapter-per-policy) to reproduce the training comparison. Edit Credit and Repairs reuse evaluation sessions. Keep all variants of a request in the same split.

The [repair branch](https://huggingface.co/nicktitterton/nanollm/tree/repair) includes two GPT-OSS-120B adapters. The root contains the self-play policy. Use `imitation/` for supervision alone. [Run a fresh repair](docs/repair-training.md#export-and-load-the-adapter) or use the saved two attempts with the CPU simulator. [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) includes losing attempts, conditional probabilities, drawings and a separate test on new installations.

The [placement-head adapter](https://huggingface.co/nicktitterton/nanollm/tree/placement-head) learned from placements that passed all short conditions. The [cycle-head adapter](https://huggingface.co/nicktitterton/nanollm/tree/cycle-head) used a second comparison over complete cycles. Neither displaced the original [general placement model](https://huggingface.co/nicktitterton/nanollm) on the original tasks. Both fit the output layer on fixed GPT-OSS states.

The [full-head adapter](https://huggingface.co/nicktitterton/nanollm/tree/full-head) learned from full-turn supervision and then played other designers over the whole 75-position menu. It contains the rank-64 policy selected by validation and three files holding 30 compact sets of weights under `controls`. Read its [test results and limitations](docs/full-turns.md#what-did-full-turn-self-play-improve) before choosing a model. For the primary three-seed ensemble, use the [compact CPU replay](docs/full-turns.md#score-two-players-offline) in the package.

The [joint-head policies](https://huggingface.co/nicktitterton/nanollm/tree/joint-head) run on a CPU with the [Joint Design tables](docs/joint-design.md#play-the-joint-design-game). These are downstream networks with a [NumPy reader](docs/joint-design.md#ask-for-an-edited-assembly). They choose one of eight combinations of tooth shape and mounting per brief. The fixed 059 cut scored as well as self-play on the reserved requests. See the [control comparisons](docs/joint-design.md#what-changed-on-the-112-reserved-requests).

The [five-choice selectors](weights/NOTICE.md) are small CPU models included with the code and Python package. Use the [example](examples/drive/README.md#pick-one-of-five-on-96-unseen-requests) to compare them on the 96 test questions. To retrain them, download `cycle-inputs` and `cycle-play` together.

To download one, several or all of these folders with no sign-in, use the Hub extra and run the commands below. The last command also [checks the published cards and licenses](reports/hub-research-check.json) against the experiment files. Give this check a new receipt path each time.

```sh
python scripts/download_experiments.py
python scripts/download_experiments.py robust placement-head
python scripts/download_experiments.py full-turns full-head
python scripts/download_experiments.py joint-design joint-head
python scripts/download_experiments.py repairs repair
python scripts/download_experiments.py motor-league motor-repair
python scripts/download_experiments.py two-drives drive-selector
python scripts/download_experiments.py shims shim-players
python scripts/download_experiments.py rebuild rebuild-players
python scripts/download_experiments.py gear-bodies elastic-gears
python scripts/download_experiments.py rim-responses
python scripts/download_experiments.py sectors sector-players
python scripts/download_experiments.py edit-ranking ranking-players
python scripts/download_experiments.py whole-pattern pattern-players
python scripts/download_experiments.py pair-trial pair-designers
python scripts/download_experiments.py load-feedback feedback-designers
python scripts/download_experiments.py open-exchange exchange-players
python scripts/download_experiments.py chain-players
python scripts/download_experiments.py reply-designers
python scripts/download_experiments.py bounded-players
python scripts/download_experiments.py start-players
python scripts/download_experiments.py neighbor-players
python scripts/download_experiments.py preserve-players
python scripts/download_experiments.py support-players
python scripts/download_experiments.py bridge-players
python scripts/download_experiments.py sign-players
python scripts/download_experiments.py inspection-players
python scripts/download_experiments.py brake-players
python scripts/download_experiments.py shuffled-players
python scripts/download_experiments.py separate-players
python scripts/download_experiments.py centered-players
python scripts/download_experiments.py tooth-combinations combination-players
python scripts/download_experiments.py one-tooth tooth-repairers
atompile verify artifacts/experiments/robust --index reports/experiments.json
python scripts/download_experiments.py --all --check-hub artifacts/checked-supplements.json
```

As with v1, the original experiments are preserved byte for byte. Their archived cards refer to an earlier stage of the project. The following licenses apply to the new work in those files and on the WIP branches. Retain the source notices.

## Licensing and attribution

- **Code** is released under the [MIT license](LICENSE), copyright 2026 Nick Titterton.
- **New AtomPile data** is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), copyright 2026 Nick Titterton. Credit Nick Titterton, AtomPile v1, link to this repository and indicate any changes. The new terms cover original data, annotations and compilation contributions only.
- **New adapter weights** are released under [Apache 2.0](third_party/Apache-2.0.txt), copyright 2026 Nick Titterton. Follow the applicable terms of the base model and retain the notices accompanying each adapter.
- **Upstream material** retains its own terms. Consult the [per-source credits and licenses](sources/catalog.json) and [object revisions](sources/objects.csv). Retain credit and links to each upstream source you use. The catalog identifies 57 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) sources, three [CC0](https://creativecommons.org/publicdomain/zero/1.0/) sources and [Tom Moore’s MIT-licensed CAD files](third_party/Diamond_Machine_Parts.LICENSE). Keep the CAD notice with derived designs. Also credit [Huddleston and colleagues, ANI-2x Release](https://doi.org/10.5281/zenodo.10108942), CC BY 4.0, for the independent correction of atom and force order.
- Processing includes subsetting, unit conversions, atom-order alignment, grouped splits, structural and label checks, derived questions and new simulation results. The [data audit](docs/data.md) describes the differences from the source distributions. No endorsement by source authors is implied.
