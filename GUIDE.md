# Using nanoLLM and AtomPile

[Project](README.md) · [Install 1.0.0](docs/release-1.0.md#install-the-command-lines) · [Results by question](RESULTS.md) · [Download guide](RELEASE.md) · [Study index](docs/INDEX.md)

Start with a single [measurement](#explore-atompile-offline), [policy match](#run-a-match-in-under-a-minute) or [simulation](#run-the-gears-on-your-cpu). For a model evaluation use [AtomBench](docs/atombench.md). For the training environments, see [the training guide](docs/training.md).

The examples below use a source checkout. For an installed copy, [make a placement](docs/release-1.0.md#make-a-placement) or [replay the seven adapters](docs/release-1.0.md#replay-the-seven-adapters).

## Explore AtomPile offline

After [installing the reader and Hub client](docs/data.md#install-just-the-reader), try a single GPT-OSS repair. The first download takes 840,620 bytes including the public and training manifests, machine definitions and credits. The other two commands work offline.

```sh
atompile download repairs --table edits test --take 1 --limit-mb 1
atompile download repairs --table edits test --take 1 --verify
atompile inspect artifacts/tables/repairs edits test --take 1 --columns id policy code
```

Use `atompile find --field forces_ev_a` to locate atomic forces, or `atompile find --edition repairs --config edits --split test --commands` to estimate a download before making it.

For a small training set, these two commands [export steady-torque repairs](docs/motor-league.md#export-measured-repairs-and-preferences) from 5.42 MB of public data. You get **396 supervised examples** and **592 preference pairs**, with all measured alternatives in a separate file. Only the first command needs a network connection.

```sh
atompile download motor-league --table decisions train --table replies train --table measurements train --limit-mb 6
atompile repair-set artifacts/tables/motor-league runs/motor-lessons --torque
```

| Question | Open in a browser | Read the measurements |
| --- | --- | --- |
| Which systems and labels are present? | [61 collections](examples/data/breakdown.html) · [Physical labels](examples/data/breakdown.html#labels) | [Table index](reports/tables.csv) · [Export to ASE](docs/data.md#export-a-labeled-sample-for-ase) |
| Which atoms occur together? | [Periodic table](examples/data/elements.html) · [Formulas](examples/data/formulas.html) · [Pair distances](examples/data/pairs.html) | [Full formula index](docs/formulas.md) · [Check very short distances](docs/data.md#inspect-or-exclude-very-close-pairs) |
| How much does the model learn? | [Matched questions](examples/data/matched.html) | [Science results](docs/data.md#what-did-gpt-oss-learn-from-the-science-questions) · [Simple controls](docs/data.md#how-much-can-simple-rules-explain) · [Score a model](docs/data.md#score-a-new-model) |
| How does this relate to the machines? | [Moving contacts](examples/contacts/moving.html) · [Drive lab](examples/drive/lab.html) | [Hydrogen displacement](docs/hydrogen.md#try-a-site) · [Solvable designs](docs/data.md#how-many-machine-requests-have-a-solution) |

## Use the v1 snapshots

The [download guide](RELEASE.md#recover-the-exact-v1-files) lists the original v1 editions and immutable revisions. After installing the Hub extra, run `python scripts/download_v1.py preferences nanollm` for a small dataset and the main adapter.

To start with the gears, `atompile download --rotors` retrieves all three rotor tables and 5,120 reducer trials in **41.59 MB**. The [same command](RELEASE.md#download-selected-tables) can retrieve a range of training questions or a single dataset split.

The [release index](reports/snapshots.json) lists 5,469 files totaling 47.45 GB. The folders live under `artifacts/snapshots/v1/`, outside Git. Copy just the folder for the task you want. Each smaller dataset includes data derived from the parent, so the sizes overlap in content.

| Folder | Size | Contents |
| --- | ---: | --- |
| [`atompile`](docs/data.md#assemble-the-complete-edition) | 42.85 GB | 98 tables covering structures, calculations, questions, parts, training inputs, design trials and held-out measurements |
| [`machines`](docs/data.md#build-atompile-machines) | 758 MB | 38,528 requests, simulator inputs and the tables for bearings, placement and assembly |
| [`carbon`](docs/data.md#train-on-carbon-sites-and-forces) | 3.10 GB | 2,073,047 carbon and hydrocarbon structures with 109,862,867 aligned site forces |
| [`sft`](docs/data.md#train-from-conversation-pairs) | 280 MB | 2,552,128 worked examples in six training sets |
| [`preferences`](docs/data.md#train-on-self-play-comparisons) | 12.9 MB | 118,171 comparisons of two designs on the same request |
| [`nanollm` and six specialists](docs/training.md#how-the-seven-adapters-fit-together) | 453 MB | Seven GPT-OSS adapters with training records, evaluation reports and examples. The base weights are separate. |

[Download the WIP supplements and experimental adapters](RELEASE.md#download-the-follow-up-experiments) separately. Their data include matched science questions, contacts during motion and GPT-OSS states for training on CPU.

**A separate [training supplement](docs/robust.md) uses the same placement requests.** It contains 8,563 answers that pass every short stress test and 3,752 comparisons against nominal choices that fail under stress. The seven v1 adapters predate these labels. On [72 further requests](docs/robust.md#first-proposals-over-complete-cycles), a model trained on this subset passed 72 of 288 full-cycle trials. The nominal control passed 55 and the original v1 policy passed 88. The [Drive Cycles supplement](docs/robust.md#what-survived-a-complete-cycle) follows both answers on 1,414 training requests. A second [matched training experiment](docs/robust.md#what-changed-on-the-short-tests) changed 479 answers after comparing both placements over complete cycles.

With the [reader](docs/data.md#install-just-the-reader) installed, verify a single dataset or the whole release offline. The last command reads one training question.

```sh
atompile verify artifacts/snapshots/v1/machines --v1
atompile verify artifacts/snapshots/v1 --all --v1
atompile inspect artifacts/snapshots/v1/atompile tasks_aligned train --take 1 --columns source task prompt
```

For model development, try the [balanced sample](docs/data.md#balance-design-and-science-in-a-training-file) and [7,238-question test](docs/data.md#check-the-recorded-predictions). A [CPU replay](docs/training.md#check-the-release-in-a-clean-directory) rebuilds the saved proposals and checks their measurements.

## Run a match in under a minute

From the checkout root, use Python 3.11 or newer. The [small environment](examples/drive/) and the two policies' moves are included. No installation or GPU is needed.

```sh
python3 src/nanollm/drive_game.py --split test --left self_play --right supervised --budget 1
python3 src/nanollm/drive_game.py --split test --left self_play --right supervised --budget 5
```

These commands score the two frozen 120B placement policies on 72 requests. Raising the budget from one proposal to five changes their pass counts from 13 versus 9 to 14 versus 15. Each pass requires every one of 36 short tests. Both policies return the best measured utility, so a pass count can rank them differently from the training objective. See [the Python interface](examples/drive/README.md) to supply your own policy or play against a different opponent.

## Run the gears on your CPU

From the checkout with uv and a C11 compiler, run the [offline example](examples/drive/README.md#try-your-own-tooth-cuts).

```sh
uv run --isolated --frozen --no-dev nanollm demo artifacts/first-pair
```

Open `artifacts/first-pair/comparison.html`. Compare two readings of the same recorded GPT-OSS prediction at a fixed mount. Both gears turn, but the uncut pair exceeds the 8 nN support limit. Switch designs and select **Peak force** to inspect the contact. Add `--program 001 102 204 303 404` to compete with both designs. Add `--challenge` for 15 load and installation conditions. Each run needs a new output directory. After installing the dependencies, the simulation works offline.

To [play two policies against each other](examples/drive/README.md#simulate-your-own-assemblies-during-play) with fresh atomic simulations, try the two programs proposed by the trained motor adapter. This uses the same bundled parts and a CPU. The trial includes a cold reverse start.

```sh
uv run --isolated --frozen --no-dev nanollm match examples/briefs/assembly.json \
  --portable --motor --full-cycle --seed 1900 \
  --left 057 124 206 300 412 --right 060 159 200 303 400
```

To [replay GPT-OSS on a CPU](docs/full-turns.md#replay-gpt-oss-on-a-cpu), apply a trained output adapter to any of 960 saved prompts. Change its strength or compare the updated ranking with the original base distribution.

```sh
uv run --isolated --frozen --no-dev nanollm turns replay --index 3
uv run --isolated --frozen --no-dev nanollm turns replay --index 3 --policy log.league
uv run --isolated --frozen --no-dev nanollm turns replay --index 10 --policy motion.direct
```

The last command [combines GPT-OSS with motion estimates](docs/fast-turns.md#try-the-language-and-motion-model). You can [export a single prompt and its model state](docs/fast-turns.md#use-one-prompt-on-another-computer), then simulate the chosen designs on another machine.

To [rank 75 mounts for one request](docs/full-turns.md#ask-a-trained-policy-for-a-physical-placement), try a geometry policy trained against an opponent that looks for failures. This uses only the printed brief. The [other six policies](docs/full-turns.md#ask-a-trained-policy-for-a-physical-placement) include the supervised and self-play controls.

```sh
uv run --isolated --frozen --no-dev nanollm turns design --index 413 --policy short-conditional
```

To test an installation of unedited gears, give two players the same brief and run the [four-condition placement match](examples/drive/README.md#test-a-new-mounting-under-load). The command saves atom coordinates, bonds and measured work. Try `--left short-league+mean` to give the learned player five short tests before committing.

```sh
uv run --isolated --frozen --no-dev nanollm turns simulate artifacts/placement \
  --request examples/briefs/cycle-placement.json --left short-league --right 121
```

To test one transmission in both directions with two drives, run `uv run --isolated --frozen --no-dev nanollm drives artifacts/my-drives`. [Inspect all eight starts](examples/assembly/drives.html), [open a measured frame in a molecular viewer](docs/two-drives.md#open-one-frame-in-a-molecular-viewer) or [change the carbon rows and shaft mounting](docs/two-drives.md#change-the-teeth-or-mounting). The example passes all four starts at prescribed speed. Only the forward start from rest passes with steady torque. To pit a design policy against an installation tester, [play the simultaneous game](docs/two-drives.md#play-against-an-installation-tester) with your own machines.

### Choose the teeth and mounting together

Use a [saved GPT-OSS observation](docs/joint-design.md#ask-for-an-edited-assembly) and the new policy to select a gear edit, write out the atoms and compare it with the intact pair on one installation. The 1.0 wheel and source checkout both contain the required inputs.

```sh
uv run --isolated --frozen --no-dev nanollm joint choose --index 1
uv run --isolated --frozen --no-dev nanollm joint simulate artifacts/joint --index 1 --draw 480
```

## Turn a corner

Try a [pair of bevel gears inside crossed nanotube bearings](docs/bevel.md#run-a-launch-on-a-cpu). The command runs both directions and saves the 10,092-atom structure, bonds, loads, motion and an offline replay in `drive.html`. Add `--original` with a new output folder to compare with the original drawing.

```sh
uv run --isolated --frozen --no-dev nanollm bevel artifacts/corner --index 1858 --refine
uv run --isolated --frozen --no-dev nanollm bevel artifacts/controlled --motor feedback --dt-fs 5
```

The second run lets both gears move freely and caps torque at three times the nominal load. With this feedback, [30 of 32 reference installations passed in both directions](docs/bevel-motor.md#how-often-did-the-reference-drive-meet-the-target). Build 1858 passed all 32 on the same motor and errors. The paired difference is uncertain. Both builds passed just six of eight installations from rest. [Compare five controllers](examples/bevel/motor.html) or [adjust the torque and cadence](docs/bevel-motor.md#try-the-motor-on-a-cpu).

## Design for a new load on a CPU

The [eight-neighbor control](docs/library.md#build-a-gear-pair-from-nearby-training-examples) can choose and simulate a new assembly offline. Copy the [request](examples/briefs/lookup.json) and change the signed load, pitch time, alignment, goal or gear order. Choose a support limit of 6 or 10 nN. From the checkout root, run

```sh
uv run --isolated --frozen --no-dev nanollm compose examples/briefs/lookup.json artifacts/my-gear --neighbors
```

Open `artifacts/my-gear/prescribed.html` to see the motion or `pair.mol` for the atoms and bonds. For the [control trained with a torque source](docs/library.md#choose-the-ranking-and-the-drive-separately), run

```sh
uv run --isolated --frozen --no-dev nanollm compose examples/briefs/lookup.json artifacts/my-motor --motor-neighbors
uv run --isolated --frozen --no-dev nanollm view artifacts/my-motor.html artifacts/my-motor --motor
```

The second run records both drives for a 15,344-atom assembly. Open `artifacts/my-motor.html` to compare them. Read `motor.json` for work, speed and failure reasons. Try `--budget 4` in a new directory to screen four programs. In the [two-cycle comparison](docs/library.md#two-cycles-on-each-installation) this helped warm starts and lost some cold reverse starts. See [both example designs at fixed speed](examples/library/lookup.html) or [the 120B model's first choice and its best of four](examples/library/motor.html).

## Try it

Open [a 700-atom bearing](examples/armchair-8/bearing.html) locally in a browser. The page is self-contained. This early example comes from the small bearing baseline. The [XYZ coordinates](examples/armchair-8/A8x17_Z22x8_0.525.xyz) and [sensitivity measurements](examples/armchair-8/sensitivity.json) are alongside it.

To use **AtomPile on its own**, [install the reader](docs/data.md#install-just-the-reader) and start with `atompile list --v1`. Use [`atompile inspect`](docs/data.md#read-a-few-rows-before-copying-everything) to find the files for a few questions or machine designs from a snapshot. Both commands run outside the checkout without a GPU or Torch.

For a small data build, use Python 3.11–3.13, uv and a C compiler. Run from the checkout root.

```sh
uv sync --frozen --extra hub --extra train --extra rl
. .venv/bin/activate
sh scripts/build-contacts.sh
atompile list
atompile fetch carbon-gap --max-gb 0.07 --reserve-gb 2
atompile build carbon-gap --reserve-gb 2
atompile status carbon-gap --verify
python scripts/curriculum.py carbon-gap --output artifacts/carbon-demo --report artifacts/carbon-demo.json
pytest -q
```

This example puts all 17,234 questions in training because they share one reduced composition. The [four-source example](docs/data.md#build-and-verify) creates a local Hugging Face dataset with validation and test questions and a separate graphene audit. It uses 62.3 MB of source data.

The [original question pool](reports/curriculum.json) has 2,956,419 distinct prompts before the force correction. Use `atompile list --selection sources/v1.json` to inspect the [exact subset](docs/data.md#reproduce-the-audited-subset). The full [download plan](sources/objects.csv) lists 3,357,546,620,070 bytes. Use `atompile status` to distinguish verified files from unprocessed inputs, normalized structures and retained labels. The model consumes an explicit curriculum drawn from these structures. A terabyte of density grids represents many fewer training examples than a terabyte of small geometries.

## Try a gear edit

After the installation above, build the CAD reference once. This fetches a pinned 132 MB archive from Tom Moore's repository. These commands run on a CPU and require no trained weights. Use a new output directory for each design.

```sh
nanollm build reference
nanollm synthesize examples/briefs/assembly.json artifacts/demo \
    --recorded examples/recordings/assembly.json --adjust-edit-prior
nanollm match examples/briefs/assembly.json --left 001 102 204 303 404 --right 000 100 204 303 404 --rounds 2 --seed 1900
nanollm challenge artifacts/demo
nanollm view artifacts/demo.html artifacts/demo
nanollm torque artifacts/demo --stiffness 100 --dt 0.01
```

The recorded GPT-OSS prediction and [adjusted edit ranking](docs/synthesis.md#does-the-teacher-overrepresent-intact-gears) rebuild the 15,104-atom assembly. The match uses two explicit programs to demonstrate a separate duel. The [five codes](docs/synthesis.md#what-can-change) specify two tooth edits and three mounting choices. Open `artifacts/demo/pair.xyz` in a molecular viewer or use `pair.mol` for the bonds. Inspect `pair.json` for mechanical constraints. A `match` compares both programs on identical disturbances. A `challenge` runs a longer panel on the exported design. The last command releases the speed constraint and lets the [output shaft move](docs/radial.md#try-the-torque-source-and-spring-together). See the [Python environment](docs/synthesis.md#play-a-match) to write a policy.

To [revise the design using simulated feedback](docs/synthesis.md#optimizing-a-new-brief), run `nanollm optimize examples/briefs/assembly.json artifacts/optimized --uniform --full-cycle`. A model start uses `--adapter artifacts/snapshots/v1/nanollm-assembly` in place of `--uniform`. Check the reported admissibility before treating any exported assembly as a candidate.

To rebuild the [15,072-atom gear pair](examples/assembly/candidate.xyz) or try other cuts, use the [187-shape library](docs/motion.md#the-complete-surface-row-library). The two numbers below are decimal masks of surface rows. A separate set of codes controls the trained model.

```sh
nanollm cuts S8 --all-rows
nanollm cuts S16 --all-rows
nanollm carve artifacts/tips --rows 12 963 --span 79.75 --axial 6 --clock 0
nanollm view artifacts/tips.html artifacts/tips
```

For placement alone, `nanollm design drive configs/beam.json artifacts/mount --opening 220` tests a single action using the precomputed drive tables. With the [trained adapters](docs/training.md), replace `--opening 220` by `--adapter artifacts/snapshots/v1/nanollm` or replace `--recorded examples/recordings/assembly.json` above by `--adapter artifacts/snapshots/v1/nanollm-assembly`. Both adapters use the full selected language model.

## Explore the experiments

| Offline viewer or example | What to look for |
| --- | --- |
| [One retry under load](examples/assembly/rebuild.html) | Compare each model with a rule based on nearby installations. At [Site 20](docs/rebuild.md#how-much-better-was-the-best-rule), one reverse start decided whether all eight passed. Inspect the atoms or download the machine to run it yourself. |
| [75 placements over full turns](examples/drive/turns-validation.html) | Compare short-trained policies on 384 validation requests. Inspect the four measured runs for any placement. |
| [Gear placement lab](examples/drive/lab.html) | Try five placements and compare with five policies on 72 requests. |
| [Pick one of five](examples/drive/practice.html) | Compare short tests with full cycles. Inspect all 20 practice trials, [play the 96 test requests](examples/drive/cycles.html) or [export the questions](examples/drive/README.md#pick-one-of-five-on-96-unseen-requests). |
| [Eight into sixteen](examples/beam/gears.html) | Scrub a force trace. Completing one rotation can still count as a failure. |
| [Editing the teeth](examples/assembly/teeth.html) | Choose **Peak force** to see the closest two atoms. New hydrogen caps appear in pink. |
| [Search and controls](examples/assembly/search.html) | Compare [25 passes with one](docs/motion.md#measured-tooth-changes) for edited and unedited teeth at the same mount. |
| [Watch a repair under load](examples/assembly/repairs.html) | Inspect the atoms at peak force and compare two [manual edits](docs/repairs.md#make-two-edits-on-a-cpu) and recheck the winner at 5 fs. |
| [Six designs for one request](examples/assembly/learned.html) | Compare [the original model, reranking, adaptive searches and a manual edit](docs/synthesis.md#six-designs-for-one-request) under identical loads. |
| [Edit a fixed installation](examples/retrofit/h16-s16/comparison.html) | Compare 23,188 atoms with 22,388 at the same mount. [Replay both machines](docs/synthesis.md#replay-two-installed-machines), inspect a [revised mount](docs/revision.md#when-the-short-test-misses-an-impact) or try the [8-tooth driver](examples/retrofit/s8-h16/comparison.html). |
| [Swap the teeth and mount](examples/assembly/crossover.html) | Isolate the effect of each change. Download the [coordinates](examples/assembly/candidate.xyz) or [bonds](examples/assembly/candidate.mol). |
| [A shared idler](examples/idler/train.html) | Examine the forces on three shafts. [Replay a four-turn pass](docs/idler.md#repeat-a-particular-installation) and the failures under different loads. A [free 4:1 train](docs/free-idler.md#what-passed-a-full-output-turn) also tests both contacts under steady input torque. Just [one of 32 installations](docs/free-idler.md#which-results-held-up) passed all step and duration checks. |
| [Sharing the load](examples/backdrive/assembly.html) | [Exchange the input and output shafts](docs/backdrive.md#measure-each-track) or inspect how staggered tracks change the support force. |
| [A 32-tooth output gear](examples/large/assembly.html) | [Rebuild the pair](docs/motion.md#turn-the-s16s32-gears) or open its [coordinates](examples/large/compact.xyz) and [bonds](examples/large/compact.mol). Compare the peak reaction before and after cutting the teeth. |
| [Why the 4:1 drive stalled](examples/large/reducer.html) | Compare the distance turned and work delivered by all 16 designs at [64 installations](docs/four-to-one.md#where-did-the-output-stop). |
| [Speed trials](examples/assembly/speed.html) | Inspect the peak reaction and delivery of nine designs or [repeat a case](docs/motion.md#repeat-a-particular-case). |
| [A twisting motor shaft](examples/bevel/shaft.html) | Compare [shaft and tooth speeds](docs/bevel-launch.md#when-does-the-shaft-end-turn-backward) as a controller drives a flexible gear through its first quarter pitch. |
| [Follow a moving hydrogen](examples/contacts/moving.html) | Compare two gear contacts over time. [Try a site](docs/data.md#read-a-moving-contact) where three methods prefer three different steps. |
| [A hydrogen at the bushing](examples/contacts/forces.html) | Compare force models and [inspect four electronic structure calculations](docs/contacts.md). |
| [A model-selected bearing](docs/bearings.md) | Inspect the [658 atoms](examples/placement/bearing.xyz) and [all five proposals](examples/placement/bearing.json) at 4.2 nN. |

## Reproduce the machine data

Build [LAMMPS](https://github.com/lammps/lammps/tree/stable_22Jul2025_update3) with the supplied script or set `NANOLLM_LMP` and `NANOLLM_CH` to an existing executable and the pinned `CH.airebo` potential. The downloaded source tree is outside version control.

```sh
sh scripts/build-lammps.sh lammps-stable_22Jul2025_update3
nanollm build reference
nanollm simulate --jobs 4
nanollm build bearings
nanollm verify
python scripts/map_gears.py P6-P6 B8-B8 S8-S8 S8-S16 S16-S16 B8-S16 B8-S8 S8-H16 H16-S16 S16-S32 --workers 6
python scripts/export_gears.py
python scripts/benchmark_drive.py
```

These are long, resumable experiments. A single smaller check is `nanollm measure A8x17_Z22x8_0.35`. The original bearing control in `weights/` is useful for regression tests. The language-model runs use `scripts/encode.py` and `scripts/train_spark.py`.

## What a score means

A design is a constrained program specifying geometry. A gear program selects center distance, axial offset and tooth register. A bearing program selects a sleeve radius, length and register. The environment exhaustively evaluates these placement options, giving an upper bound on this grid. The separate [assembly experiment](docs/synthesis.md) also edits carbon rows on both gears and caps exposed bonds with hydrogen. This larger search samples up to 1,951,488 possible assemblies per request. The [worked example](docs/synthesis.md#worked-manual-example) explains how to export coordinates, a bond graph and a trajectory.

A static score is only a screen. [A moving follower](reports/gear-checks.json) tracked the intended ratio while producing a force spike about twenty times the predicted static reaction. [Independent DFT checks](reports/md22.json) expose large torque errors in compressed carbon interfaces. No result establishes synthesizability, lifetime, physical efficiency or safety.

## Artifacts and attribution

Raw files, full models and runs stay in ignored directories. The code and reports are tracked. Preserve the upstream attributions in [the catalog](sources/catalog.json) and the [Moore license](third_party/Diamond_Machine_Parts.LICENSE) with any derived release. Each [model](configs/models.json) has its own upstream license. No automatic uploads or remote training calls run during installation, tests or data inspection.
