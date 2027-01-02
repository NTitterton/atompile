# Working with AtomPile

[Install the 1.0.0 package](release-1.0.md#install-the-command-lines) to inspect the tagged editions. For model evaluation, [download just the 896 prompts](atombench-data.md) across 608 problems.

[Find tables by field and estimate transfer sizes](#find-a-table-before-downloading), [stream examples from Hugging Face](../RELEASE.md#stream-a-few-rows-first) or [download an exact v1 snapshot](../RELEASE.md#recover-the-exact-v1-files). The published card and license notices are recorded separately from the original manifest.

[**Explore the v1 breakdown**](../examples/data/breakdown.html) to see where the data came from, find frames with several labels, compare the science tasks used for fitting, inspect how many machines have solutions or find a table by its fields. It runs offline without the raw corpus. Open a source family to see individual collections and their citations. The [pair lookup](../examples/data/pairs.html) links minimum distances to physical frames and the text the models saw.

| Goal | Where to start |
| --- | --- |
| Explore a local copy | [Storage by table](#what-occupies-the-4285-gb) · [After v1](#what-came-after-v1) · [Install the reader](#install-just-the-reader) · [Read a few rows](#read-a-few-rows-before-copying-everything) · [Verify a copy](#verify-a-single-copy) |
| Work with coordinates | [Element coverage](#which-elements-are-represented) · [Formula lookup](../examples/data/formulas.html) · [Source browser](#browse-the-sources-offline) · [Labeled XYZ](#export-a-labeled-sample-for-ase) · [ASE](#use-atompile-with-ase) · [Stream batches](#stream-structures-for-training) · [Trace a label](#resolve-a-question-by-id-or-row) |
| Predict forces | [Which labels occur together](#which-measurements-occur-together) · [Carbon edition](#train-on-carbon-sites-and-forces) · [Hydrogen fit](hydrogen.md) · [Gear contact coverage](#what-the-search-found) · [Eight neighbors](#how-close-is-the-rest-of-the-neighborhood) · [Force ordering](#verify-force-labels-before-fitting) · [Reserved trajectories](#recover-the-order-of-a-reserved-trajectory) |
| Train a designer | [Supervised examples](#train-from-conversation-pairs) · [Balanced sample](#balance-design-and-science-in-a-training-file) · [Preference pairs](#train-on-self-play-comparisons) · [Held-out evaluation](#score-a-new-model) · [Science accuracy](#what-did-gpt-oss-learn-from-the-science-questions) · [Matched Science](#matched-science) |
| Simulate machines | [Compare two designs from 3.5 MB](#compare-two-machines-without-running-a-simulation) · [Task counts and solvability](#how-many-machine-requests-have-a-solution) · [Machine edition](#build-atompile-machines) · [Drive Cycles](robust.md#use-the-drive-cycles-training-supplement) · [Restore the simulator](#run-a-design-episode-from-a-snapshot) · [Atoms and bonds](#from-a-program-to-its-atoms-and-contacts) |
| Rebuild the collection | [Frozen inputs](#reproduce-the-audited-subset) · [Complete snapshot](#assemble-the-complete-edition) · [Training coverage](#how-much-of-the-collection-reached-the-model) |

## What happened to the original files?

**AtomPile includes a selection from every scientific source.** It keeps 36,028,913 of 632,130,285 examined structures, or 5.70%. [Sampling rules](../project-design.md#1-atompile) vary by source. The download also includes data we generated, such as gear launches, design requests and self-play results. Training then drew from a [smaller curriculum](#which-sources-supplied-the-training-examples).

The main **42.85 GB** edition contains the processed tables. To change the sampling rules you need the relevant original files. The [source index](../sources/objects.csv) gives their URLs, sizes and checksums. [The selection](../sources/v1.json) fixes the 2,404 files we used. Of these, 2,357 files covering 1.75 TB have upstream Hugging Face links. The other 47 come from FAIR, Caltech, Zenodo and GitHub. A copy of the selection lets you [request those same objects](#reproduce-the-audited-subset) while their upstream hosts still serve them. It cannot restore a file that disappears from its source.

For a smaller rebuild, [choose individual original files](#choose-original-files-by-size). You can see the bytes and number of retained frames before deciding whether to fetch a file.

To see the list without transferring payloads, run `atompile list --v1 --objects`. For a machine-readable list, add `--json`. To check existing raw files and their saved receipts, run `atompile status --v1 --raw PATH` with the path to the raw directory. Add `--verify` to reread the contents. See [the storage guide](../RELEASE.md#how-much-space-do-i-need) for the size of the tagged downloads.

The [full audit](../reports/atompile.json) covers 2,268,438,651,571 verified bytes in 2,404 objects from 61 sources. Every downloaded raw object and every normalized table was hashed again. Of 2,585 objects in the original [lock](../sources/objects.csv), 181 remain outside this build. We completed 59 sources, retained 20 of 90 Materials Project phonon files and 23 of 134 QM9 density files. The [sample](../reports/atompile-sample.json) and [core](../reports/atompile-core.json) audits are earlier subsets. Avoid adding their counts.

| What the readers counted | Observations |
| --- | ---: |
| Input structures examined | 632,130,285 |
| Omitted by the sampling rules | 596,101,369 |
| Rejected geometries in ALEX 2D | 3 |
| Retained physical frames | 36,028,913 |
| Atom positions across those frames | 1,217,739,432 |
| Frames with energies | 29,774,774 |
| Frames with forces | 29,805,485 |
| Frames with native stress | 14,897,346 |
| Frames with charges | 15,876,071 |

The last four rows overlap. The trajectory and calculation readers wrote 26,325,568,594 bytes of normalized frames and 5,243,801,735 bytes of associated measurements. The Moore archive is the remaining 131,712,399-byte input. Its atoms and bonds are counted separately. See [the sampling rules](../project-design.md#1-atompile) before using these numbers to estimate coverage of a material or property.

## Find a table before downloading

Open the [searchable table guide](../examples/data/tables.html) from a downloaded checkout. Search for `forces_ev_a` or `load_work_ev`. Choose an edition and split, then choose the row range. The page shows the stored Arrow types, links to the pinned Hub directory and prints the exact download and verification commands. Search and calculations run offline. Keep the [license and credit files](../RELEASE.md#licensing-and-attribution) with the data.

The same [index](../reports/table-guide.json) ships in the wheel. Use `atompile find` for published tables and `atompile list` for upstream source objects. All search words must match somewhere in the edition, configuration, split or top-level column names. Each `--field` requires an exact column. A column's presence does not guarantee a non-null measurement. See [label coverage](#which-measurements-occur-together) before choosing a training set.

```sh
atompile find --field positions_angstrom --field forces_ev_a
atompile find load_work_ev --split test
atompile find --edition atompile --config frames --split pool --schema
atompile find --edition repairs --config edits --split test --commands
```

The last command prints a recipe for the first row. The [installed reader](#install-just-the-reader) can run it anywhere with write access. Add `--take 500` to ask for 500 rows, `--offset 1000` to begin at row 1,000 counting from zero, or `--all-rows` for the rest of that split. `--json` includes the machine-readable plan, columns and pinned revision for every match. Nothing in `find` fetches or executes the recipes.

**Why can one row cost 52.86 MB?** In `atompile/frames/pool` the first row shares a Parquet file with many others. Requests fetch every shard the range touches. In an empty directory the same one-row request for `repairs/edits/test` takes 840,620 bytes including the two manifests, source credits, license and action definitions. When several requests share a folder, use the printed `--plan` command to account for files already present. The byte limit applies after fetching the manifests. Network overhead varies.

```sh
atompile download repairs --table edits test --take 1 --limit-mb 1
atompile download repairs --table edits test --take 1 --verify
atompile inspect artifacts/tables/repairs edits test --take 1 --columns id policy code
```

`inspect` prints stored binary values as JSON objects with a `$base64` key. For native bytes, use the [Python reader](#read-a-few-rows-before-copying-everything). The guide indexes splits separately, including related examples shared across editions. Do not add their row counts to estimate unique machines.

To recreate the page from the checked-in index, the first command needs no network or datasets. To verify the entire [directory builder](../scripts/table_guide.py), start with complete copies of the v1 datasets and the later datasets in their default folders. The second command fetches missing manifests into `artifacts/tables` and verifies each local Parquet shard's hash, count, field names and types against the index. Omit `--fetch-manifests` to work strictly offline when the manifests are present.

```sh
python scripts/table_guide.py --from-index --page examples/data/local-tables.html
python scripts/table_guide.py --verify --page examples/data/tables.html --fetch-manifests
```

## Split the transmission games by installation

Use `atompile installations --download --limit-mb 2 --parquet runs/gear-training.parquet` to [group the Shims training games](installation-groups.md) by physical setting. The 9,909 rows represent 79,272 simulated starts at 1,536 installations. Each row keeps its original action labels. A validation fold contains every mounting and measured repeat of its sites. The same reader can add later editions and reject inconsistent copies.

## Compare two machines without running a simulation

[Install the reader](#install-just-the-reader) with the Hub extra. These two commands download **3,532,826 bytes** in total, including the manifests, source notices and licenses. They read two public tables from each experiment.

```sh
atompile compare fixed-gears --download --limit-mb 3
atompile compare fixed-torque --download --limit-mb 2
```

Each row of the output compares two designs on the same 192 installations. Pass counts include all four starts per installation, both directions at speed and from rest. The difference column gives the left value minus the right value, as a fraction for counts. An asterisk marks the planned primary comparison.

| Experiment | Self-play design | Best starting design | Paired difference and middle 90% interval |
| --- | ---: | ---: | ---: |
| [Fixed Gears](permanent.md#which-machine-worked-on-new-installations), prescribed speed, score | 0.57774 | 0.46473 | +0.11301 [+0.08723, +0.13775] |
| [Fixed Torque](fixed-torque.md#what-happened-when-the-motor-could-slow-down), all starts passed | 10/192 | 13/192 | −0.01562 [−0.05208, +0.02083] |

**Use the tables offline.** Leave off `--download` after the first use. Pass `--root artifacts/experiments` to read full snapshots instead of the default partial downloads in `artifacts/tables`. Choose another pair, compare the first 24 installations at half the timestep or check the first 32 over three turns. The JSON output includes the pinned manifest digest, counts by start and the seed used to draw 8,192 paired resamples of whole installations. The shorter panels repeat installations from the main test.

```sh
atompile compare fixed-gears --left trained --right rule
atompile compare fixed-gears --panel refine --json
atompile compare fixed-torque --panel endurance
```

**Where the scores come from.** The [reader](../src/atompile/comparison.py) joins the four measurements to each mounting, checking that the candidate and installation agree. It checks work credit against recorded energy and assigns zero credit to every failed start. The score averages the mean and the minimum credit. Fixed Gears credits the fraction of input energy delivered to the brake. Fixed Torque instead credits the fraction of target brake work, capped at one. It also changes the cold start and acceptance rules. Compare designs within each experiment.

The last lines report total brake work divided by total input energy on exactly the starts that both passed. Input includes positive drive work and any net draw on stored energy. For example, the fixed-speed self-play design delivered 68.90% on the 626 shared starts. Its absolute brake work was 2.1% lower. This conditional fraction can be high even if most installations fail. The intervals describe installation variation for fixed designs and leave retraining variability open.

The [designer comparison](controls.md#compare-the-designs-from-the-public-tables) uses the same command. It compares the self-play winner with a search that kept the supervised weights fixed while retaining successful edits. Both saw measurements from the simulator. `--right known` compares against local mutations using a promising pair of tooth cuts. The experiment used new installations and selected a different opening from the one in Fixed Gears.

```sh
atompile compare designer-control --download
atompile compare designer-control --right known
```

The [steady motor comparison](motor-league.md#compare-the-released-machines-and-editors) has two distinct tests. The first fixes each chosen machine across all 192 installations. The second uses a single repair chosen by each policy for each of 96 different installations. Each command downloads only the three tables needed for its own test.

```sh
atompile compare motor-league --download
atompile compare motor-league --panel live --download
```

The hardware study compares training under torque with training at fixed speed. The repair study compares the last torque adapter with the supervised policy it started from. Use [the training iterator](motor-league.md#build-offline-examples-for-the-same-game) for learning from this dataset. Keep `editor` and `assignment` out of training and selection. Both describe the same 96 installations, including 636 shared starts.

### Which starts still pass after both checks?

`--repeats` matches individual launches to the original measurements. The first 24 installations have a repeat at half the maximum timestep. The first 32 have a separate repeat at triple the nominal duration. The [reader](../src/atompile/repeats.py) verifies the same designs and exact normalized installation inputs before comparing verdicts.

```sh
atompile compare fixed-gears --repeats --download
atompile compare fixed-torque --repeats --json --download
atompile compare motor-league --repeats --left motor --right frozen --download
```

**Lost** counts passes that fail on the repeat. **Gained** counts failures that pass. **Both** counts passes retained from the original. For instance, at half step the original Fixed Torque machine still passed 57 of 96 launches. Four earlier passes failed and four earlier failures passed. Use `--json` for the zero-based installation, drive, start and original verdict of each change in `results.original.refine.changed`.

Only the first 24 installations have all three measurements. The table counts an installation once when every start passed in **each** run. The first column of counts gives the number that passed that same subset in the original test.

| Experiment | Machine | Original out of 24 | Passed all three out of 24 |
| --- | --- | ---: | ---: |
| [Fixed Gears](permanent.md) | Self-play / Original | 22 / 17 | **20 / 17** |
| [Fixed Torque](fixed-torque.md) | Self-play / Original | 3 / 3 | **3 / 3** |
| [Designer Control](controls.md) | Online / Frozen | 18 / 16 | **16 / 16** |
| [Motor League](motor-league.md) | Motor / Speed | 1 / 1 | **1 / 1** |

Equal counts can refer to different installations. In Fixed Torque the self-play machine passed all three runs on installations 7, 15 and 23. The original did so on 15, 17 and 19. In Motor League the two machines passed on 16 and 9 respectively. See `all_three.indices` for the full list per design. These checks describe sensitivity to the integration step and duration. They add no independent installations, and they keep the rotors rigid.

## Which sources supplied the training examples?

The [guide](../examples/data/breakdown.html) uses the same figures. Switch the sort order between verified size, physical frame count, corrected questions and science prompts used by the model. Under **Science**, pick a task to see the sample sizes and test scores for its sources. Rebuild it from this checkout with `python scripts/breakdown.py reports --out artifacts/breakdown.html`.

The [source table](../reports/science-sources.csv) links every collection to its origin, authors and revision. The [audit](../reports/science-sources.json) records how often each collection contributed to the model. This summary uses the catalog families. Input sizes are decimal GB. The two rightmost columns count different sets of questions.

| Family | Sources | GB verified | Physical frames | Aligned questions | Fitting questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| PubChemQC, PM6 and B3LYP | 2 | 982.670 | 6,131,789 | 454,944 | 0 |
| Molecules, including OMol25 and ANI | 7 | 425.195 | 13,456,659 | 631,276 | 7,976 |
| Interfaces, OC20 | 3 | 316.672 | 2,947,835 | 89,947 | 4,319 |
| Electron density, QM9 | 1 | 173.186 | 22,885 | 22,733 | 511 |
| Materials, LeMat | 2 | 139.670 | 2,424,835 | 311,565 | 7,777 |
| OMat24 | 11 | 123.133 | 1,735,927 | 376,566 | 9,334 |
| Surfaces, OC22 and OC25 | 2 | 72.216 | 247,104 | 87,200 | 3,177 |
| Lattice vibrations, Materials Project | 1 | 27.138 | 46,494 | 44,558 | 1,128 |
| Solids, including Alexandria | 17 | 6.993 | 8,833,078 | 862,572 | 16,677 |
| Dedicated carbon collections | 14 | 1.434 | 182,307 | 74,409 | 6,782 |
| Machine parts, Moore CAD | 1 | 0.132 | 0 | 0 | 0 |
| **Total** | **61** | **2,268.439** | **36,028,913** | **2,955,770** | **57,681** |

**What a large download buys.** PubChemQC accounted for 43.3% of the verified bytes. It supports [3,065,769 pairs of calculations](#comparing-computational-methods) and contributes 454,944 questions to the reusable collection. The frozen curricula for the seven adapters used none of those questions. By contrast, the solids family supplied 28.9% of the science questions used for fitting on just 0.31% of the verified bytes.

**Which columns to compare.** Aligned questions count all three splits of [the corrected pool](#question-pool). Fitting questions count the distinct science prompts the [placement and force policies](#how-much-of-the-collection-reached-the-model) learned from, including local force tasks with their own representation. Some of the original labels were subsequently corrected. Dividing the last column by the previous one would mix tasks and versions.

**Which compositions made it through.** The [formula lookup](formulas.md#look-up-a-formula) counts 2,491,925 reduced formulas in the ordinary pool. Only 1,286 supply half the training frames. For the placement adapter, [1,257 test questions](formulas.md#how-much-of-the-test-was-unfamiliar) ask about element sets absent from its 37,201 science training questions.

**Where the machine data lives.** The CAD archive supplied 91 reference records. The [machine environment](#run-a-design-episode-from-a-snapshot) and [design games](#assembly-study) use separate tables for geometries, forces, motions, requests and decisions. The placement game alone has 14,008 training requests, 13,008 self-play requests, 1,232 validation requests and 2,432 test requests. Repeated play on these requests contributes to the [duel count](training.md#how-much-training-ran-on-the-spark).

**Where the carbon data lives.** The [carbon edition](#train-on-carbon-sites-and-forces) selects by elements and force availability across 34 sources. Its 2,073,047 structures include eligible frames from the molecule and material families above. Adding that number to the dedicated carbon row would count some structures twice.

### What did GPT-OSS learn from the science questions?

**Performance varies sharply by task.** On 2,502 multiple-choice questions across 1,734 held-out compositions, the selected placement adapter got 1,339 correct. Weighting each question equally gives 53.52%. Weighting each of the eight tasks equally gives the science benchmark result of 56.33%. This uses the [corrected force labels](#independent-alignment-with-the-authors-archive). The original score was 56.35%.

Each entry under a model is a count of correct first answers. The three checkpoints use the same menus. The frequent option is the most common **answer letter** for the task in the 25,001 continuation training examples. The shuffled column is the expected correct count if we give each test question a randomly reassigned answer from the selected model within the same source and task. It preserves broad answer frequencies while breaking the match between a prediction and a particular structure.

| Question | Test | Sources | Frequent | Shuffled | Base model | Supervised | After self-play |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identify an element | 500 | 32 | 123 | 126.3 | 149 | 378 | 382 |
| Largest signed force component | 500 | 30 | 85 | 83.4 | 84 | 87 | 90 |
| Angle interval | 320 | 33 | 54 | 72.2 | 59 | 108 | 105 |
| Count nearby sites | 320 | 34 | 95 | 77.1 | 29 | 142 | 131 |
| Higher midpoint density | 320 | 2 | 162 | 160.0 | 159 | 212 | 211 |
| More positive Löwdin charge | 300 | 1 | 150 | 150.0 | 77 | 287 | 288 |
| Lower energy | 200 | 2 | 102 | 101.0 | 99 | 103 | 103 |
| Phonon stability | 42 | 1 | 29 | 29.0 | 28 | 29 | 29 |
| **Total** | **2,502** | **35 distinct** | **800** | **799.0** | **684** | **1,346** | **1,339** |

- The selected model identified 76.4% of missing elements. That task drew from 32 sources. Its 96% charge comparison result came entirely from OMol25. Both inputs included neighboring elements and distances. Neither accuracy alone establishes what calculation the model performed. See the [coordinate and option perturbations](training.md#does-the-model-read-the-coordinates).
- On 500 force questions, a uniform choice among the six signed axes would average 83.3 correct. Self-play changed 344 answers compared with supervision. It fixed 62 mistakes and lost 59 correct answers. The underlying force vectors are useful for other training objectives even where these prompts proved difficult.
- For phonons the model always answered stable. It classified all 29 stable structures and missed the 13 unstable ones. A lookup of the most frequent training label reproduces its accuracy. Of 200 energy comparisons, 198 came from one LeMat trajectory collection.
- Scientific test items came from 35 of 61 collections. Sampling, grouped splits and label availability affect those numbers. The 135 source and task combinations range widely in size. Avoid comparing source rankings across different mixes of tasks.

The [source and task table](../reports/science-scores.csv) includes test counts, fitting counts from the continuation stage, legal-menu confidence, original and aligned correct counts, and the effect of self-play. `gained` and `lost` count changes in correctness. `changed` also counts switches between two incorrect options. The [summary](../reports/science-scores.json) records all three checkpoint hashes for the predictions, option frequencies and per-task checks. No test labels were used in fitting the frequency control. The expected shuffled count is exact. For a group of one, shuffling necessarily reproduces the original decision.

To reproduce both tables, keep the original test predictions alongside the checkout and use a separate output directory.

```sh
python scripts/science_scores.py artifacts/snapshots/v1/atompile \
  --sha256 20b84e9d89e715a40861e1a9ba3f82c594bc3515b16da71b01a2a65a1e2d6122 \
  --predictions runs/continuation/gpt-oss/test --out artifacts/science-scores
```

### How much can simple rules explain?

**Knowing the elements nearly saturates the charge task.** In 276 of 300 comparisons the two central atoms have different elements. Look up which element won more often in that unordered pair in the continuation training questions. This gets 275 of 276 right. GPT-OSS gets 274 right. On the other 24, both sites have the same element. The model gets 14 right. The training examples require a charge difference of at least 0.06 e with the same sign under both Löwdin and Mulliken analysis. This selection favors clear contrasts.

The [controls](../reports/science-controls.csv) use only the information printed on each question and a small table of [training counts](../reports/science-priors.json). The table gives correct answers on the same test set as above. Each rule resolves a tie by taking the first displayed option.

| Task | Rule | Correct | GPT-OSS after self-play | Total |
| --- | --- | ---: | ---: | ---: |
| Element | Choose the option most often correct when offered | 347 | 382 | 500 |
| Force | Point away from the first neighbor along its largest component | 133 | 90 | 500 |
| Angle | Calculate from the printed offsets | 320 | 105 | 320 |
| Count | Compare printed radii to the cutoff | 320 | 131 | 320 |
| Density | Prefer the shorter distance | 219 | 211 | 320 |
| Charge | Vote by element pair | 286 | 288 | 300 |
| Energy | Prefer the larger minimum separation in the displayed coordinates | 96 | 103 | 200 |
| Phonons | Predict the more common training label | 29 | 29 | 42 |

The two geometry calculations account for 404 of the 411 extra correct answers. On the remaining tasks the rules get 1,110 correct and the model gets 1,103. They solve different questions. Overall the model alone gets 262 right and the rules alone get 673 right. These are retrospective diagnostics. The charge and element controls cannot establish which cues GPT-OSS used.

- **Elements.** Each candidate's score is its number of training wins plus one divided by its appearances plus two. Only the four menu symbols matter. On the 148 questions where all four come from the eleven elements always considered as distractors, the rule gets 85 right and GPT-OSS gets 117. On the other 352 the scores are 262 and 265.
- **Density.** There are 120 ties at the printed precision. Choosing uniformly between the tied options would give the distance rule an expected 222 correct overall. Only 26 questions compare pairs of identical elemental composition.
- **Energy and force.** The energy heuristic ignores periodic images and atomic identity. The force rule uses the first listed offset and ignores all other interactions. These are controls for a benchmark. They are unsuitable for driving a simulation.

The [full checks](../reports/science-controls.json) include validation, all ties, paired wins and individual tasks. Both machines regenerated all three files byte for byte. To run the [rules](../src/atompile/science_rules.py) on public prompts, use a science-only exam. The answering process can run with just Python's standard library, the training counts and `prompts.jsonl`.

```sh
atompile exam artifacts/snapshots/v1/atompile artifacts/science-practice --sections science
python src/atompile/science_rules.py artifacts/science-practice/prompts.jsonl artifacts/rules.jsonl
atompile score artifacts/science-practice artifacts/rules.jsonl
```

To verify the paired results against the original checkpoint responses, run `python scripts/science_controls.py artifacts/snapshots/v1/atompile --out artifacts/science-controls`. The three counting rules use only the 25,001-question continuation training split. The remaining rules use no fitted values.

### Matched Science

[Compare the questions side by side](../examples/data/matched.html). Rotate a group together, reveal the answers and read the original prompt. The [force examples](../examples/data/matched.html#force) use the displayed offsets for position and the full force vector for direction. The [charge examples](../examples/data/matched.html#population) show only distances because the player receives no neighbor angles. The viewer uses the first group encountered per training source and task.

The [Matched Science supplement](../cards/matched.md) asks what a model can infer when the cues above fail. It has **129,210 questions from 38 sources**. The 47.28 MB folder contains 30,379 complete blocks of related questions. Within a block the symbols are identical and each answer wins exactly once. The measurements change. The original v1 benchmark and model selection are unchanged.

| What stays fixed in a block | Training | Validation | Test | Correct on test with the simple rule |
| --- | ---: | ---: | ---: | ---: |
| Element menu and all displayed neighbor symbols | 88,276 | 2,972 | 2,800 | 700 / 2,800 |
| Force question, neighbor symbols and signed direction away from nearest | 30,636 | 1,152 | 354 | 59 / 354 |
| Charge method, center element and neighbor symbols for each site | 2,758 | 138 | 124 | 62 / 124 |
| **Total questions** | **121,670** | **4,262** | **3,278** | **821 / 3,278** |

The controls score exactly 25%, 16⅔% and 50% on their respective tasks by design. Use this set to check whether an answer changes appropriately as geometry varies. The inputs are incomplete descriptions of a system. Properly balancing these cues does not make the remaining force or charge problem deterministic. The test has 2,239 reduced compositions from 18 sources. Of the 354 force questions, 300 come from OMC25 and 54 from silicon nitride. Of the 124 charge questions, 122 come from OMol25 and two from PubChemQC. Performance on these small, deliberately balanced samples has a different interpretation from average performance on the originals.

**Selection and provenance.** Starting with `tasks_aligned`, the [builder](../scripts/match_questions.py) excluded the 68,025 source rows behind the earlier science and local-force questions. It also removed repeated masked neighborhoods before changing any menus. All 94,048 element questions now have four possible answers taken from actual sites with the same listed neighboring elements in the same order. For force and charge it preserved the original prompts and answers. It retained the original train, validation and test assignments by composition. Never train on the matched test rows or their parents. A previous run on the complete aligned pool might already have seen the questions.

The [audit](../reports/matched-audit.json) checked each block, the excluded rows, the source links and every training completion. A separate [replay](../reports/matched-physics.json) reconstructed all answers from 2,655 physical tables using 2,073 input objects. The 1,518 ANI-2x training questions about forces include 332 answers that changed after site alignment. Both machines produced identical reports and [dataset manifests](../reports/matched.json).

**Run an exam.** Only give the player `prompts.jsonl`. Keep group memberships, keys and source metadata private during inference. The following commands reproduce the validation controls. Replace the rules with a model response file to score a different player.

```sh
matched=artifacts/experiments/matched
pin=1110f1fa4faefb2ba21bb52ef63506af5470d0351f75c89df2da164abf8cdbdf
atompile verify "$matched" --sha256 "$pin"
atompile exam "$matched" artifacts/matched-practice --sha256 "$pin"
python src/atompile/science_rules.py artifacts/matched-practice/prompts.jsonl artifacts/matched-answers.jsonl
atompile score artifacts/matched-practice artifacts/matched-answers.jsonl
```

The matched subset also has training conversations compatible with the [supervised examples](#train-from-conversation-pairs). Fit using only `prompt` and `completion`. The composition in `group` can give away a masked element.

```python
from datasets import load_dataset

source = "artifacts/experiments/matched"
train = load_dataset(source, name="supervised", split="train", streaming=True)
entry = next(iter(train))
print(entry["prompt"][0]["content"])
print(entry["completion"][0]["content"])
```

To rebuild in a separate directory use the following commands. The second command verifies the block structure without needing the full parent. Supply `--parent artifacts/snapshots/v1/atompile` to check the link to each original question too.

```sh
python scripts/match_questions.py --out artifacts/rebuilt-matched --report artifacts/new-matched.json
python scripts/check_matched.py artifacts/rebuilt-matched --sha256 "$pin"
python scripts/matched_physics.py artifacts/rebuilt-matched --sha256 "$pin" --out artifacts/physical-replay.json
```

#### What can distances tell us after matching?

A [retrieval baseline](../scripts/matched_neighbors.py) uses only the supervised examples and the public prompts. It predicts the answer from one training record with the most similar geometry. The rules were [fixed](../configs/matched-neighbors.json) before looking at retrieval accuracy. These are scores of the retrieval algorithm. GPT-OSS has not answered these new prompts.

| Task | Validation correct | Test correct | Test accuracy | Matched control |
| --- | ---: | ---: | ---: | ---: |
| Element | 1,125 / 2,972 | 1,093 / 2,800 | 39.0% | 25.0% |
| Force | 252 / 1,152 | 67 / 354 | 18.9% | 16.7% |
| Charge | 102 / 138 | 95 / 124 | 76.6% | 50.0% |

For elements, compare the 36 pairwise distances among the origin and eight listed neighbors. Pad missing positions with the origin. Require the training element to be one of the four choices on the new menu. Four test items matched the distance vector of a training item exactly. Their compositions differed and the retrieved answers were all wrong. Erasing element symbols and using rounded local distances loses information.

For forces, make the same distance comparison, then bring the neighbor offsets into alignment by an orthogonal least-squares fit, including reflections. Transform the signed unit vector by the same fit and choose its largest signed component. For charges, compare the two ordered lists of up to five radii with zero padding. Consider both orders of every training pair. The charge rule got both questions right in 38 of 62 matched pairs. The force rule never got all six directions right in a block. The [report](../reports/matched-neighbors.json) includes all sources and block counts.

```sh
python scripts/matched_neighbors.py artifacts/matched-practice/prompts.jsonl artifacts/retrieved.jsonl
atompile score artifacts/matched-practice artifacts/retrieved.jsonl
python scripts/score_neighbors.py --out artifacts/matched-neighbors.json
```

The last command rebuilds both exams and checks every prediction against the standard scorer. Near ties are recomputed with decimal arithmetic from the printed precision before taking the first training example in ID order.

## Which measurements occur together?

Use the [label explorer](../examples/data/breakdown.html#labels) to check training, validation, test or audit frames by composition and number of periodic axes. The eight combinations below partition the 29,947,057 training frames. Each row requires **exactly** the listed fields in the aligned physical stream. A frame is one calculation or one step along a trajectory. The same geometry can have several measurements.

| Fields in a training frame | Frames | Pure carbon or C and H only |
| --- | ---: | ---: |
| Energy, Forces, Stress | 12,444,992 | 329,109 |
| Energy, Forces, Charges | 7,866,304 | 948,398 |
| Charges | 5,095,064 | 166,855 |
| Energy, Forces | 4,294,910 | 219,683 |
| Forces | 115,199 | 115,199 |
| Energy | 73,470 | 706 |
| Energy, Forces, Stress, Charges | 50,331 | 9 |
| None of these four | 6,787 | 4,886 |
| **Total** | **29,947,057** | **1,784,845** |

**For a force model**, 24,771,736 training frames supply 818,744,674 force vectors. Requiring an energy in eV as well leaves 24,656,537 frames from 44 sources with 795,704,874 force vectors. All 115,199 force-only training records come from `carbon-gardner`. In the carbon and hydrocarbon subset the same choice takes you from 1,612,398 to 1,497,199 frames. [Stream the aligned labels](#stream-structures-for-training) with `split="train"`, `carbon_only=True` and `required=("energy", "forces")` to recover the smaller count.

**For a joint energy, force, charge and stress model**, just 50,331 training frames have all four. They all come from `lemat-rho`. Four are pure carbon and five have both carbon and hydrogen with no other elements. A joint objective that can mask missing fields has many more examples to draw on. Check the method and convention first.

- `charges_e` reports Löwdin charges for OMol25, Mulliken charges for PubChemQC and Bader charges for LeMat. PubChemQC also supplies native total energies and other properties in [a separate table](#comparing-computational-methods). The energy column above counts only `energy_ev`.
- The 12,495,323 training frames with stress include 10,372,610 marked `colabfit unnormalized`, 2,069,229 in kbar, 39,710 from Materials Project and 13,774 marked `colabfit ev/a3`. The column `stress_native` retains the original convention. Mixing raw values would give an inconsistent target.
- The [full table](../reports/label-coverage.csv) includes fields for method, software, native stress convention, atom counts, force alignment and split. `E` means energy, `F` forces, `S` native stress and `Q` site charges. A dash means none of these four. `first` and `first_within_source` count first occurrences assigned by the geometry index **before** filtering. Counting those flags after a label filter can miss a repeated geometry that acquired the requested field in a later calculation.
- The [counts by split](../reports/label-coverage.json) include a separate audit partition. The [scanner](../scripts/label_inventory.py) replays all four physical streams, then matches the source counts, composition splits, periodicity flags, carbon selection and force alignment against three existing reports. The scanner saves each partition with a receipt so you can resume after an interruption.

```sh
python scripts/label_inventory.py artifacts/snapshots/v1/atompile \
  --sha256 20b84e9d89e715a40861e1a9ba3f82c594bc3515b16da71b01a2a65a1e2d6122 \
  --work artifacts/labels/parts --out artifacts/labels
```

## Which elements are represented?

[Open the interactive periodic table](../examples/data/elements.html) from the checkout or filter the [element counts](../reports/elements.csv). The physical frames contain **102 elements**, from hydrogen through nobelium. Hydrogen and carbon account for 62.6% of the 1,217,739,432 positions. There are **982,292,038 site force vectors**. The table below shows a selection of elements of interest for machine design.

| Element | Sources | Frames containing it | Atom positions | Positions with a force | Fitting geometries containing it |
| --- | ---: | ---: | ---: | ---: | ---: |
| H | 35 | 22,885,412 | 423,686,936 | 293,221,731 | 18,274 |
| C | 48 | 22,711,086 | 338,899,590 | 253,286,482 | 24,814 |
| N | 37 | 18,449,564 | 66,655,159 | 49,718,959 | 11,210 |
| O | 35 | 5,843,105 | 34,718,310 | 33,040,845 | 11,833 |
| Si | 32 | 1,071,442 | 11,494,054 | 11,400,021 | 3,744 |
| B | 28 | 905,037 | 6,152,267 | 6,149,500 | 3,244 |
| Ge | 25 | 455,153 | 5,496,520 | 5,495,739 | 1,139 |

**How to count.** A methane structure counts as one frame each for C and H, with one carbon position and four hydrogen positions. Frames include different calculations on the same geometry. The last column counts each of the 59,989 distinct geometries behind the science fitting examples once per element. It includes atoms outside the local environments shown in the prompts. Presence in that column alone says little about what a model learned.

**How much is pure carbon?** There are 183,471 carbon-only frames and 2,083,566 with both carbon and hydrogen and nothing else. Of these, 178,041 and 1,895,006 respectively have site forces. Those two sets make up the [carbon edition](#train-on-carbon-sites-and-forces). The other carbon-bearing frames also contain one or more additional elements.

**How big is one example?** The median frame contains 18 atoms, the 90th percentile 78, the 99th percentile 208 and the largest 680. Of the 36,028,913 frames, 17,649,756 report no periodic boundaries and 18,379,157 report periodicity along all three axes. A slab in a periodic cell may include vacuum. The boundary flags alone do not identify bulk materials. The much larger CAD assemblies live in [separate machine tables](#assembly-study).

Reproduce the [counts by split and composition](../reports/elements.json) from the pinned parent. Use the [release index](../reports/snapshots.json) for `PARENT_SHA`.

```sh
python scripts/elements.py artifacts/snapshots/v1/atompile --sha256 "$PARENT_SHA" --out artifacts/elements
python scripts/element_view.py artifacts/elements --out artifacts/elements/view.html
```

## How close do two elements get?

Use the [interactive pair lookup](../examples/data/pairs.html) or query the [distance table](../reports/separations.csv.gz) with the Python standard library. Choose any two of the 102 elements, including two of the same kind. Of the 5,253 combinations, 5,040 occur at least once within 2 Å and 340 do so in at least 1,000 physical frames. In the training partition those counts fall to 4,918 and 324.

Two elements can share a formula yet never come close. Measure the shortest separation between the two in each frame. For example, a structure with four C–H distances of 1.1 Å contributes one C–H result to the interval above 1 Å through 1.5 Å. It may also contribute a C–C or H–H result. Each frame contributes **at most once per element pair**. Avoid summing across pairs to count frames.

- Use the published positions and lattice in Å. Enumerate periodic images using the reciprocal lattice to bound translations. Count different images of a single site, excluding its zero translation. For an isolated atom there is no same-element pair. A crystal with one atom per cell does have a same-element distance.
- Distances are grouped at upper endpoints 0.5, 1, 1.5, 2, 2.5, 3 and 4 Å, followed by everything farther away. The bounds include equality. A distance alone does not establish a bond. The final bin includes only frames containing both elements or a qualifying same-element pair.
- Count frames, frames with site forces, first occurrences of exact coordinate keys globally and first occurrences within a source. A global first occurrence can have been measured by a different method from later copies. Count the 59,989 distinct ordered geometries behind the original fitting questions separately. A pair elsewhere in such a structure need never appear in the prompt.
- Check the [first frame of every physical table](../reports/separation-checks.json) with ASE's neighbor list, a separate image search. Of 2,403 frames containing 76,263 sites from 60 sources, 1,527 were periodic. All 17,097 pair classifications matched. This is a deterministic sample. It includes no randomization or estimate of sampling error.
- Investigate any approach at or below 0.5 Å separately. Such examples can represent intentionally high-energy configurations. A short distance is a reason to inspect a row before using it for a specific task. The v1 snapshot and historical model selections stay fixed.

```sh
python3 scripts/element_pairs.py H C --within 2 --split train
python3 scripts/element_pairs.py C Si --within 2 --split fit --csv
```

Use `all` for the entire collection, `fit` for structures behind the model training questions, or a single physical partition. The [audit](../reports/separations.json) lists the table columns. Values for consecutive intervals are separate, so add them to get cumulative counts. The **eligible** count in the command output includes the final bin. The force and repeat columns do not apply to the separate fitting sample.

### Which short separations are visible in the questions?

For each question, take the closest instance of an element pair that a reader can identify using the **prompt alone**. At 2 Å this gives 785 different element pairs in the 57,681 science and force questions used for fitting. All 59,989 full geometries behind those questions together contain 1,205 different pairs within 2 Å. One question can compare two frames. Several questions can use a single geometry. The two left numeric columns count calculations, including repeated measurements. The two right columns track the actual fitting examples.

| Pair within 2 Å | All train frames | Train frames with forces | Distinct fitting geometries | Fitting prompts showing the separation |
| --- | ---: | ---: | ---: | ---: |
| [C–C](../examples/data/pairs.html#C-C/2/prompts) | 17,302,075 | 12,172,032 | 21,397 | 16,837 |
| [H–C](../examples/data/pairs.html#C-H/2/prompts) | 17,802,068 | 12,650,802 | 13,491 | 9,952 |
| [H–H](../examples/data/pairs.html#H-H/2/prompts) | 16,730,799 | 11,634,955 | 13,544 | 8,003 |
| [C–Si](../examples/data/pairs.html#C-Si/2/prompts) | 446,086 | 418,070 | 538 | 319 |

The [question table](../reports/prompt-pairs.csv.gz) separates task, source and role. No answer key, atom ID or hidden center element is used in the calculation. The [summary](../reports/prompt-pairs.json) counts 30,985 prompts with at least one identifiable pair at 2 Å or less. The other 26,696 use larger separations or mask the symbols needed to identify such a pair.

- With coordinates, include distances between displayed neighbors as well as from the center, using the printed precision. Prefer the listed center distance in local force prompts. Ignore masked symbols and multiple-choice distractors.
- For electron density, phonon stability and site charge, use only the listed radial separations. The prompts lack the angles needed to place the neighboring sites relative to each other.
- For energy, compare sites within each displayed configuration independently. No new translated images are inserted. Rounding and periodic images can change which side of a threshold an example falls on.
- Rebuild all 65,419 fitting, validation and test records using `python scripts/prompt_pairs.py "$pile" --sha256 "$pin"` with the full v1 snapshot and its manifest hash. The Mac and Spark regenerated identical files.

### Inspect or exclude very close pairs

The [review](../reports/close-pairs.json) located **1,365 frames with an approach at or below 0.5 Å**, or 0.0038% of the total. A second pass selected candidates by distance and used ASE to enumerate the actual images. All 1,395 counts grouped by source, split and element pair agreed with the full tabulation. There were 1,790 individual pairs in 1,350 distinct ordered geometries. All flagged frames have forces. OMol25 supplied 442 and the Gardner and GAP carbon sources together supplied 286.

| Partition | Physical frames | Distinct geometries | Aligned questions using any flagged row | Matched questions removed in complete groups |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,178 | 1,163 | 305 | 290 |
| Validation | 82 | 82 | 8 | 6 |
| Test | 105 | 105 | 28 | 0 |
| Separate audit | 0 | 0 | — | — |

Of the 57,681 inputs used for fitting, 16 science prompts, four local force supervision prompts and one local force play prompt relied on a flagged structure. Only four prompts showed a separation this short between two identifiable elements. None of the 2,502 science test questions used a flagged geometry. One of the 2,048 local force test questions did. None of the frozen results have been recomputed with these exclusions.

For a study targeting less compressed environments, use [PairReview](../src/atompile/proximity.py) to mark rows or exclude them. Apply it only to batches from the snapshot used to open the review. For raw geometry, supply `frame_batches` output, which carries the coordinate hash. The review uses IDs for questions. Pass the **configuration** name, such as `science` in SFT or `matched_questions` in Matched Science. The [checked totals](../reports/close-audit.json) include the Carbon and SFT editions. Every flagged matched block moves together to keep all answer counts balanced.

```python
from atompile.proximity import PairReview
from atompile.snapshot import Snapshot
from atompile.stream import frame_batches

pile = Snapshot("artifacts/snapshots/v1/atompile")
review = PairReview(pile, "reports")
checked = []
for batch in frame_batches(pile.root, source="carbon-gap", split="train", sha256=pile.sha256):
    flagged = batch.filter(review.flags(batch, "frames"))
    checked.extend(flagged["source_row"].to_pylist())
    remaining = review.exclude(batch, "frames")
print(len(checked))
```

The [site table](../reports/close-pairs.csv.gz) gives zero-based `i` and `j` and the lattice translation added to `j`. The [question table](../reports/close-questions.csv.gz) links the geometry hashes and IDs, while [complete blocks](../reports/close-blocks.csv.gz) includes the accompanying examples. The visible flag applies only to the model inputs that were independently checked against their prompt text.

### Are the closest pairs already present upstream?

**All 1,790** flagged site pairs also lie at or below 0.5 Å in the corresponding source files. The [source comparison](../reports/close-origins.json) verified 535 original objects from 18 sources, totaling 594,856,820,057 bytes. For every flagged site pair, it checked the object SHA-256 against the v1 inventory, recovered the source row and matched the ordered geometry hash, elements, periodic image and peak force. The distance calculation used the upstream coordinates and cell before conversion to the snapshot's storage precision.

The largest absolute change was 0.0000127 Å or less. The closest approach was 0.02010448 Å between two hydrogen sites in `alex-2d/co/co_40.parquet` at source row 31,685. Treat this as an extreme input. The agreement establishes what the original file contained. It does not establish physical plausibility. This check covered the pairs flagged in v1 and did not search for additional pairs just outside the cutoff.

The [row-level comparison](../reports/close-distances.csv.gz) preserves all fields and row order of the site table. The extra columns give the upstream separation in Å, the maximum force magnitude in that frame in eV/Å and the SHA-256 of the upstream object. The force maximum can occur at a different site.

### Rebuild the distance checks

Use the full v1 snapshot, the Matched Science supplement, ASE and a C11 compiler. All source scans are local. The first four Python commands run independently. The Spark used batches of 2,048 for the distance counts and the Mac used 4,096. The resulting CSV and JSON matched byte for byte.

```sh
pile=artifacts/snapshots/v1/atompile
pin=20b84e9d89e715a40861e1a9ba3f82c594bc3515b16da71b01a2a65a1e2d6122
python scripts/separations.py "$pile" --sha256 "$pin"
python scripts/separation_checks.py "$pile" --sha256 "$pin"
python scripts/close_pairs.py "$pile" --sha256 "$pin"
python scripts/prompt_pairs.py "$pile" --sha256 "$pin"
python scripts/separation_report.py
python scripts/close_report.py
python scripts/check_proximity.py
python scripts/pair_view.py --check
pytest -q tests/test_pair_reports.py tests/test_separations.py
```

The additional origin check requires the raw objects and their local receipts. To do a fresh independent read, use a new cache directory. Subsequent runs on the same receipts can reuse their results.

```sh
python scripts/close_origins.py "$pile" --cache runs/close-origins --out reports/close-origins.json
python scripts/close_distances.py "$pile" --cache runs/close-origins
```

## What occupies the 42.85 GB?

The [table index](../reports/tables.csv) lists each combination of dataset, table and split. Use it to find the fields, row count, files and compressed bytes before choosing a download. The [storage report](../reports/storage.json) measures the compressed Parquet pages for each field as well. Nested fields count under their top-level column. File headers and metadata contribute to file sizes separately.

| Part of the parent | Tables | Splits | MB on disk |
| --- | ---: | ---: | ---: |
| Physical structures | 1 | 2 | 26,325.57 |
| Electronic and vibrational measurements | 5 | 7 | 5,386.04 |
| Flexible gears and rigid controls | 4 | 4 | 3,902.20 |
| Placement and revision | 13 | 25 | 3,080.14 |
| Index and label checks | 7 | 16 | 2,468.03 |
| Science questions and examples | 8 | 26 | 1,024.12 |
| Reference systems and bearings | 13 | 15 | 234.98 |
| Assembly and program selection | 14 | 38 | 100.50 |
| Large gears and commissioning | 11 | 17 | 96.54 |
| Tooth edits and mounting studies | 8 | 23 | 73.35 |
| Other drive tests | 7 | 10 | 30.40 |
| Contact calculations | 7 | 7 | 0.42 |
| Provenance, environment, card and manifest | — | — | 125.41 |
| **Total** | **98** | **190** | **42,847.69** |

All sizes are decimal. These groups partition the files. The same physical event can have a structure, an entry in an index, several calculations and a worked example. Summing table rows would count many events more than once.

- The `frames` table contains 12.56 GB of coordinate pages and 9.42 GB of force pages. Together those fields account for 51.3% of the whole parent. To fit a force model, use [aligned batches](#stream-structures-for-training) or [AtomPile Carbon](#train-on-carbon-sites-and-forces).
- For flexible gear motion, `mobile_frames` stores positions, velocities and forces at 2,504 times. It takes 3.39 GB. In the rigid-body trials the tables usually store a reference geometry and its angles, or just summary measurements. For example, all 76,288 `powered_motion` records take 23.29 MB.
- For language training, the 442 MB `tasks_aligned` table includes all three splits. The smaller [supervised edition](#train-from-conversation-pairs) includes only the training split along with five other tasks. Keep evaluation prompts out of optimization.

To recompute the two reports, verify the v1 copies and read the Parquet metadata without contacting the original sources.

```sh
python scripts/describe_tables.py artifacts/snapshots/v1 --index reports/snapshots.json --out artifacts/directory
```

## What came after v1?

Use the same [Hub setup](../RELEASE.md#recover-the-exact-v1-files) and [download guide](../RELEASE.md#download-the-follow-up-experiments) for these public research folders. Run `python scripts/download_experiments.py --all`, or give a list of folder names. Existing copies are checked before use.

The [research index](../reports/experiments.json) covers 98 additional datasets and 33 experimental model releases. The Spark verified all 7,256 files, 21,869,051,452 bytes. These folders live under `artifacts/experiments`. The datasets occupy 19,361,882,433 bytes in total. They reuse v1 inputs and add new measurements and labels. Their counts overlap the main release.

| Dataset folder | Contents | Intended use |
| --- | --- | --- |
| [robust](robust.md#read-the-supplement) | 14,008 placement grids, 8,563 worked choices, 3,752 contrasts | Train for mounting errors and different operating conditions |
| [robust-cycles](robust.md#use-the-drive-cycles-training-supplement) | 1,414 requests, 6,714 simulations, 25,452 grades | Compare short tests with a complete turn on training machines |
| [cycle-inputs](#start-from-the-prompt-states) | 4,896 frozen GPT-OSS states, 24,480 proposed placements with short measurements | Run selection policies on a CPU without generating the proposals again |
| [cycle-play](#learn-from-the-five-proposals) | 4,800 complete games, 24,000 placements, 27,724 distinct full-cycle motions | Learn from all four outcomes per action or compare proposals in self-play |
| [full-turns](full-turns.md) | 10,944 prompts and GPT-OSS states, 820,800 placements, 147,072 distinct motions and 3,283,200 grades | Fit policies with all 75 actions and evaluate a single proposal under four conditions |
| [bevel](bevel.md#read-the-bearing-game-as-data) | 10,092 atoms, 2,592 right-angle builds, 31,896 prescribed-speed records and 1,018 torque launches | Recover initial structures, play the bearing game or compare speed feedback with a fixed motor |
| [bevel-control](bevel-control.md#play-a-training-round) | 82 programs, 96 installations and 7,296 launches including repeats | Choose a mount and motor settings to start in both directions |
| [bevel-forces](bevel-forces.md#read-the-paired-force-fields) | 508 complete assemblies, 20,506,944 neural force vectors, 12 fragments | Compare four force predictions and AIREBO at fixed positions, then inspect electronic calculations on two local regions |
| [bevel-restart](bevel-launch.md#what-happened-after-the-switch) | 8 restarts, 1,208 frames, 2,416 member predictions across all 10,092 sites | Recompute energy balance after a force switch. Use the four neural trajectories only to diagnose model failures |
| [bevel-launch](bevel-launch.md#follow-one-shaft-through-the-frames) | 46 trajectories, 2,280,046 samples, 1,510 atomic frames with forces and velocities | Check how a flexible shaft twists when the motor reads its speed at the end |
| [bevel-flex](bevel-flex.md#read-the-contact-pairs) | 387 initial structures, 766 minimized structures and 11,595,708 force vectors | Study the effect of relaxing both gears and bearings at a frozen shaft angle |
| [edited-fields](joint-design.md#read-the-edited-atom-positions) | 15 gear pairs, 137,592,000 stationary poses and 227,700 motion estimates | Reconstruct each cut and learn how changes to the teeth affect force and torque |
| [rivals](rivals.md#read-and-replay-the-release) | 3,456 design decisions, 110,592 offered installations and 69,120 training launches split by seed | Compare local, frozen, direct and self-play strategies or build supervised repair examples |
| [repair-episodes](repair-training.md#reconstruct-the-two-round-games) | 288 decisions in two-round episodes, 24 shared with Repairs, and 288 test sessions across three policies | Join by `shared_id` for the two common rounds. Compare the last 96 requests by installation index |
| [edit-credit](repair-credit.md#replay-the-released-comparisons) | 2,304 prompts with two masks, 288 groups of competing replies, 99 preference pairs and 480 evaluation sessions | Compare which examples teach a successful edit and measure the value of readings on transfer |
| [repairs](repair-training.md#replay-the-data-without-a-gpu) | 288 self-play decisions, 1,152 replies, 5,760 training launches, 1,248 two-edit sessions across policies | Study the influence of simulator feedback, or recover the exact commands and compare transfer on 192 requests |
| [joint-design](joint-design.md#play-the-joint-design-game) | 320 gear briefs, 21,932 direct launches, two eight-way choices with four measured stresses | Train a designer and a tester, or reconstruct each seated assembly |
| [static-load](static-load.md#what-passed-both-tests) | 280 fixed and 82 repair trials with 11,601,088 force vectors, plus one pilot | Compare rigid motion with signed torque under flexible teeth |
| [fixed-gears](permanent.md#which-machine-worked-on-new-installations) | Nine deployments, 4,320 validation launches and 9,472 test launches | Use a machine from GPT-OSS self-play unchanged or separate the effects of reliability and delivered energy |
| [designer-control](controls.md#compare-the-designs-from-the-public-tables) | 852 training decisions, 17,040 launches and six validation winners evaluated on 192 common installations | Pair by installation and account for shared training with Repairs |
| [bevel-pitch](bevel-launch.md#what-happened-after-36-ps) | Eight 36 ps runs, 576 motor decisions and 1,160 full atomic frames | Reconstruct two feedback laws from the readings before each command |
| [mounting-changes](mounting-changes.md#when-did-each-change-help) | Six mixed mountings on 192 installations, 4,608 starts | Hold tooth cuts fixed, then separate shaft spacing, axial position and starting tooth using the two Fixed Gears endpoints |
| [gear-balance](static-load.md#restart-data-and-verified-lineage) | 128 flexible stationary tests of fixed designs, plus 49 continuations with the same forces and restraints | Link each restart to the exact parent state and rebuild the sensitivity tests |
| [bevel-open-loop](bevel-open-loop.md#which-drive-tracked-the-target) | Six flexible drive histories with 1,620,006 samples and 870 full atomic frames | Compare constant torque with feedback or exchange the last 23 recorded commands. Shares early states with Bevel Pitch |
| [fixed-torque](fixed-torque.md#what-happened-when-the-motor-could-slow-down) | 2,976 steady-torque starts on three hardware designs from Fixed Gears. Includes 253,518 samples | Compare motor regimes and [rebuild atomic velocities](fixed-torque.md#replay-a-launch-as-atoms) |
| [motor-league](motor-league.md#read-motor-league) | 852 decisions with 3,408 proposals and 29,852 simulated starts over all splits | Play the [two-player game](motor-league.md#play-one-training-round), replay proposals from the recorded distributions or [compare repairs](motor-league.md#compare-the-released-machines-and-editors) |
| [two-drives](two-drives.md#did-the-additional-tooth-choices-help) | 111,104 launches, both rotor graphs, 2,048 candidate masks and all nine fixed machines | [Compare the machines](two-drives.md#compare-the-recorded-machines) and the [GPT-OSS selector](drive-selector.md#replay-the-selector-without-a-model). Train only on the search stages |
| [shims](shims.md#did-self-play-improve-the-mounting) | 2,000 games, 95,376 simulated starts, 12 adapter policies and two rotor graphs | [Choose a mounting on CPU](shims.md#choose-a-mounting-for-a-new-installation) or [play the two-player game](shims.md#play-a-simultaneous-game). Use only games/train for learning. Keep repeated sites together |
| [mounting-repeats](mounting-repeats.md#what-changed-at-a-smaller-step) | 30,432 matched starts including 12,192 earlier Shims measurements. Four step limits and two durations | [Check consistent labels](mounting-repeats.md#check-the-labels-without-a-model) on 128 training sites. [Group the repeated installations](installation-groups.md) before using train and validation splits |
| [rebuild](rebuild.md#did-a-single-retry-improve-the-installed-gear) | 1,408 training games and 125,976 starts across both splits, including 33,624 from Shims | [Compare a draft with the repair](rebuild.md#restore-a-measured-start-as-atoms) and [group the repeated installations](installation-groups.md). Keep all four test panels out of training. |
| [gear-bodies](gear-bodies.md#reconstruct-a-shape) | 5,632 proposed changes, 12 pairs, 99 atomic states and 7,680 launches | [Compare brake torque under two mass limits](five-loads.md#how-much-torque-did-the-lighter-gears-deliver). All tables are for practice. |
| [sectors](sectors.md#play-one-training-game) | 996 training and 440 test games, 10,052 spring measurements and 13,640 decisions | [Move carbon at fixed mass](sectors.md#what-worked-on-the-new-gear-bodies). Keep edits from the same search together. The spring response omits contact and motion. |
| [elastic-gears](elastic-gears.md#read-one-complete-trial) | 94 trials, 834 whole-gear states with positions and forces and 30 repair histories | [Follow a site](elastic-gears.md#follow-a-carbon-site) through load and release in two fixtures. These practice trials include interrupted runs. |
| [edit-ranking](ranking-tables.md#which-index-refers-to-which-edit) | 996 training menus from Sectors, 335 new test menus, 15,075 decisions | [Rate one exchange at a time](edit-ranking.md#did-the-gears-improve) with or without counts of better offers |
| [whole-pattern](pattern-tables.md#try-a-round) | 1,024 training and 480 test requests, 24,576 contact panels, 9,120 outcomes | [Choose all 16 teeth](whole-pattern.md#did-the-teeth-need-to-repeat) at a specified installation |
| [rim-responses](rim-responses.md#read-one-release) | 606 proposed edits, 1,316 states and 512 releases | [Check which atoms moved back](rim-recovery.md#which-gears-returned) after removing a local load |
| [tooth-combinations](combination-tables.md#read-the-two-versions-of-a-prompt) | 1,504 requests, 49 measurements per request, 32,768 contact panels | [Combine changes](tooth-combinations.md#did-the-120b-designer-use-combinations) and check any balanced drawing against eight signed loads |
| [one-tooth](repair-tables.md#play-one-request) | 73,696 outcomes for keeping the drawing or changing one tooth on the same 1,504 requests | [Repair a combination](one-tooth.md#did-the-training-gain-survive) and compare an additive estimate with a measured cost |
| [fixed-rim](fixed-tables.md#make-a-two-tooth-move) | 49 drawings with costs at fixed shaft settings, 32 subsets of five selected changes | Ask [whether one gear works everywhere](fixed-rim.md) and recompute the penalty of an edit |
| [pair-trial](pair-tables.md#propose-a-change) | 1,504 requests, each with 49 initial measurements and 432 trials of two nearby cuts | Spend [one more simulation](pair-trial.md) and keep the incumbent if the proposal fails |
| [rim-histories](rim-histories.md#follow-one-push) | 17 shifts after unloading from six gear drawings, with reversals and sampled energy paths | Follow [a reversal](rim-reversal.md) after the rim settles at a new position and check what happens along the path |
| [rim-angles](angle-transfer.md#try-a-different-set-of-angles) | 480 requests with 2,048 angles per turn and a second grid of two fixed designs at 128 installations | [Test a tooth pattern](angle-transfer.md) at different angular resolutions or vary [one factor at a time](fixed-rim.md#which-change-reversed-the-result) |
| [rim-limits](rim-limits.md#find-the-lightest-working-shape) | 56 trials across six families of static tests, including matched interior shapes and opposite loads | Find a [shape under a mass limit](load-paths.md) and check deflection, return and stability |
| [loaded-mesh](loaded-mesh.md#read-an-atomic-state) | Two gears deforming together, one calibration and 1,024 attempted stationary contacts | Compare [rigid and flexible teeth](loaded-mesh.md) at the same input angle and signed load |
| [gear-rims](gear-rims.md#from-the-released-tables) | 60 distinct followers with size, stationary contact and rigid launch comparisons | Compare [diameters](small-rim.md), [edit the teeth](mixed-teeth.md) or reconstruct rotors without a CAD installation |
| [machine-practice](practice-tables.md#download-only-the-questions) | 384 original questions, 288 reordered prompts and 19,488 recorded decisions | Try [seven practice events](machine-practice.md) and recompute the physical results and score of each entrant |
| [tooth-directions](reversible-teeth.md#choose-your-own-mix) | 500,192 signed local errors, 27,851 competitive designs and the exact optima for every directional mix | [Choose a direction mix](reversible-teeth.md#choose-your-own-mix) or compare the same drawing at three spacings |
| [rim-signals](rim-signals.md#guess-the-sign) | 33 sets of moving-rim simulations and 15 assignments of static force | Read [short traces](warm-rim.md) or compare [several contact regions](shared-load.md) on the same gear |
| [balanced-gears](balanced-gears.md#which-files-do-i-need) | Interior repairs tested under different rim profiles, loads and interatomic interactions | Check [mass and shaft balance](balanced-rim.md) before testing compliance or [changing the teeth](two-rims.md) |
| [trimmed-gears](trimmed-gears.md#recover-the-chain-choices) | Two search paths, 2,604 proposed cuts and 120 signed loads | Track the [nine openings](edge-trimming.md) and repeat each mass comparison |
| [tooth-launches](tooth-launches.md#compare-an-opening) | Follow 6,656 tooth patterns from estimated motion to 4,096 direct launches | Read the [search protocol](indexed-motion.md) and follow the four selections and two controls across every launch |
| [load-feedback](feedback-tables.md#compare-the-prompts) | 1,024 training requests shared with Pair Trial and 960 new test questions with both prompts, all trials and signed contact measurements | Compare two prompts on [the same mounting](load-feedback.md), then replay every game |
| [exchange-loads](flexible-exchange.md#read-a-gear-before-and-after-an-edit) | Six gears with model scores, nominations by six methods and signed loading and recovery states | [Vote on edits](flexible-exchange.md) and check whether the finished gear gets stiffer without adding atoms |
| [gear-recovery](gear-recovery.md#inspect-the-proposed-repair) | Four prepared gears, 88 equal-mass edits and atomic return measurements | Read the [preparation](prepared-gears.md) and the [cold repair](return-exchange.md) as two responses to one missed return |
| [repeated-loads](repeated-loads.md#follow-a-release) | Follow 288 scheduled load cycles and compare 96 independent pushes | Compare [consecutive releases](load-sequences.md) after one extra pulse |
| [repair-cycles](repair-cycles.md#track-the-repaired-rim) | Follow four equal-mass repairs through 192 successive loads | Track the [same 29 atoms](repair-sequences.md) across two sequences |
| [gear-service](gear-service.md#find-a-gear-under-a-mass-limit) | Rank torque and mass after 144 signed pushes and 5,120 launch tests | Use the [paired static and motion tests](crossed-gears.md) to score 18 gears |
| [open-exchange](exchange-tables.md#play-on-cpu) | 996 training and 440 evaluation drawings, with signed moves and local responses | [Trade two chains](open-exchange.md) at constant mass and compare both players with engineering controls |
| [atombench](atombench-data.md#download-the-questions) | Read all 896 prompts for 608 AtomBench problems without exposing scores | Hand a model the [question text](atombench-data.md) for practice and both transfers |
| [trim-repairs](trim-repairs.md#compare-the-five-methods) | Compare five ways to repair a trim under the same mass limit | Study 247 possible transfers and the [seven tested exchanges](trim-exchange.md) |
| [start-repairs](start-repairs.md#try-an-edit) | Make one equal-mass tooth change after seeing 128 starts | [Select one repair](launch-repair.md) and score its gains and losses with a CPU |
| [neighbor-repairs](neighbor-repairs.md#play-a-recorded-repair) | Predict a one-tooth repair from local teeth and the starting report | [Replay a paired repair study](neighbor-repairs.md) across 512 new drafts |
| [peak-contacts](peak-contacts.md#inspect-a-held-contact) | Hold two gear interiors at the same peak angles | [Recover forces](peak-contacts.md) at 256 fixed-hub contacts |
| [repair-paths](three-repairs.md#follow-a-repair-path) | Trace three tries on each of 128 unseen gears | [Follow one draft](three-repairs.md#follow-a-repair-path) through three measured edits |
| [prepared-contacts](contact-preparation.md#follow-the-same-sites-on-both-paths) | Separate a change of shape from the effect of tooth contact | [Compare the forces](contact-preparation.md) after letting each gear settle on its own |
| [preserve-repairs](protected-starts.md#keep-the-good-starts) | Compare 98,304 edits and their gains and losses | [Keep the working starts](protected-starts.md#keep-the-good-starts) on 2,048 new gears |
| [event-prompts](atombench-data.md#nine-more-tasks) | 9,024 prompt presentations across nine events with rotation and grouping IDs | [Submit a torque bid](atombench-data.md#nine-more-tasks) |
| [support-repairs](paired-supports.md#rebuild-the-repaired-gears) | Rebuild 34,319 carbon programs and replay 31 policy and baseline decisions per matched menu | [Choose a support or load a wheel](paired-supports.md#rebuild-the-repaired-gears) |
| [bridge-search](two-bridges.md#explore-the-two-bridge-designs) | Stream 2,424,022 eight-edit programs and replay three mass budgets, search and signed load tests | [Read a program and rebuild a wheel](two-bridges.md#explore-the-two-bridge-designs) |
| [carbon-lineages](evolving-paths.md#retrace-an-exchange) | Trace equal-mass carbon exchanges and reconstruct the entire search tree from the stock wheel | [Trace a wheel from its parent](evolving-paths.md#retrace-an-exchange) |
| [balanced-cuts](all-cuts.md#play-a-search-budget) | Rebuild 207 balanced gears and compare rankings under an inspection budget | [Choose the first four](all-cuts.md#play-a-search-budget) in a mass class |
| [gear-inspections](one-inspection.md#inspect-a-gear-from-tables) | Review 98,304 single-tooth changes across 2,048 new drafts with launch checks and follow-up trials | [Try to catch a lost start](one-inspection.md#inspect-a-gear-from-tables) |
| [shaft-trials](common-drive.md#reuse-the-matched-starts) | Compare four transmissions with matched speeds, motor, brake and start conditions | [Reconstruct launches and drive intervals](common-drive.md#reuse-the-matched-starts) |
| [light-machines](light-drive.md#rebuild-all-126-gears) | Join 1,008 signed static loads to 224 matched starts on five light gears and two controls | [Rebuild all 126 gears](light-drive.md#rebuild-all-126-gears) |
| [torque-levels](tested-torque.md#compare-the-torque-levels) | Compare 320 two-step load paths, including two starting shapes of one gear, and replay 26 bids per drawing | [Compare the two atomic states](tested-torque.md#compare-the-torque-levels) |
| [split-gears](split-paths.md#rebuild-a-split-wheel) | Trace split carbon paths through 12 searches, regrade 256 signed load attempts and replay paired motion | [Build an edited wheel](split-paths.md#rebuild-a-split-wheel) |
| [brake-tolerance](cold-loads.md#replay-all-eight-wheels) | Read both time steps for 5,120 starts across eight equal-mass wheels. Each gear has 128 starts at five brake settings | [Compare two wheels](cold-loads.md#replay-all-eight-wheels) |
| [event-results](direct-events.md#compare-single-answers) | 126,336 constrained replies, 126 score rows and the launch masks for comparing edits on the same drafts | [Compare launch repairs](direct-events.md#compare-single-answers) |
| [split-tolerance](split-mount.md#replay-a-drive-at-three-spacings) | Compare three shaft spacings and two startup profiles for the split wheel and its parent, with both time steps and the original input rotors | [Replay a signed launch](split-mount.md#replay-a-drive-at-three-spacings) |
| [contact-checks](contact-checks.md#read-a-matched-launch) | Recover the motor records behind 4,998 matched cases, reconstruct 279 wheels and verify the closest atom pair at the saved instants | [Read a matched launch](contact-checks.md#read-a-matched-launch) |
| [five-brakes](five-brake-design.md#try-a-two-cut-game) | Edit a 16-tooth wheel, challenge it at one opening and recover 25,298,560 launch estimates on five loads | [Try a two-cut game](five-brake-design.md#try-a-two-cut-game) |
| [second-gears](second-split.md#recover-a-second-split) | Rebuild the carbon supports and compare six nominations at each mass with load, release and drive records | [Trace a lighter drawing](second-split.md#recover-a-second-split) |
| [fine-brakes](fine-cuts.md#compare-an-individual-start) | Compare three field estimates on 2,221 wheels and trace 6,400 direct contact launches to their starting positions | [Inspect a start and replay a shortlist](fine-cuts.md#compare-an-individual-start) |
| [gap-repairs](two-atoms.md#inspect-a-repaired-gear) | Rebuild 243 repairs and compare signed tests for every two-carbon restoration and the selected exchanges | [Inspect one repair](two-atoms.md#inspect-a-repaired-gear) |
| [cut-permutations](shuffled-cuts.md#play-a-shuffled-game) | Replay 1,920 practice games and 480 new gear problems with the edits and openings rearranged | [Play a shuffled game](shuffled-cuts.md#play-a-shuffled-game) |
| [triple-starts](three-neighbors.md#read-the-forecast-tables) | Forecast a start, replay direct contacts and compare the results at two time steps on 512 new gears | [Read the forecast tables](three-neighbors.md#read-the-forecast-tables) |
| [tooth-subsets](restore-symmetry.md#trace-an-edit-in-atompile) | Trace 69 wheel shapes through 204 single additions and all 726 orders, with both time steps and the original start masks | [Look up a tooth or start](restore-symmetry.md#trace-an-edit-in-atompile) |
| [rim-replays](rim-replays.md#replay-a-wheel) | Read 120 unsolved drawings on their own, replay all 7,680 decisions and rebuild the field scores and direct tests | [Replay a wheel](rim-replays.md#replay-a-wheel) |
| [held-shapes](held-shapes.md#read-a-loaded-gear) | Reconstruct the 64 signed requests on each selected gear and compare the whole-pair positions and forces after relaxation | [Read a loaded gear](held-shapes.md#read-a-loaded-gear) |
| [shaft-windows](mount-window.md#inspect-an-opening-across-spacings) | Compare three shaft placements using 1,344 launches on seven spacings, with geometry, motor histories and matched start outcomes | [Inspect one opening](mount-window.md#inspect-an-opening-across-spacings) |
| [released-shapes](released-shapes.md#compare-a-release) | Trace the same carbon sites through isolation, loading and release with aligned coordinates, forces and an outcome for each attempted release | [Compare a release](released-shapes.md#compare-a-release) |
| [startup-readings](sparse-feedback.md#follow-a-command-from-speed-to-work) | Read the speeds and replay the startup motor | [Follow one command](sparse-feedback.md#follow-a-command-from-speed-to-work) from shaft speeds to work |
| [screens](#inspect-a-mounting) | 9,750 stationary contact summaries, 151,800 approximate motions | Compare candidate mountings before direct simulation |
| [cold-starts](bidirectional.md#play-from-the-paired-launches) | 2,491 pairs of starts in opposite directions on a 198,230-site drive | Train on orientation and tooth alignment, then measure the weaker direction |
| [governor](starting-speed.md#read-one-control-trajectory) | 144 controlled launches of a 4:1 transmission, 691,200 actions, 691,344 observations, five indexed rigid bodies | Predict failure from earlier readings, imitate the controller or restart in a live simulation |
| [contact-training](#train-on-the-contact-sites) | 2,445 frames, 2,446 sites, 2,141 force questions | Study C/H contacts resembling a rim hydrogen and a bushing |
| [matched](#matched-science) | 129,210 questions and answer keys, 121,670 supervised rows | Separate structural evidence from element and answer frequencies |
| [moving-contacts](#read-a-moving-contact) | 4,908 capped fragments, 5,008 observations, 29,760 attempted calculations, 9,822 questions | Compare force and energy models on the same instantaneous structures, diagnostic only |

Three output adapters, [placement-head](../cards/placement-head.md), [cycle-head](../cards/cycle-head.md) and [full-head](../cards/full-head.md), fit updates to the output layer using cached GPT-OSS states. Keep their parent network and inputs with them. The [joint-head policies](../cards/joint-head.md) use GPT-OSS outputs and the proposed gear assemblies as features. All four are separate from the [seven v1 adapters](training.md#v1-adapter-snapshots).

```sh
atompile verify artifacts/experiments --all --index reports/experiments.json
atompile verify artifacts/experiments/moving-contacts --index reports/experiments.json
```

### Store experiments on more than one drive

For an external SSD, give each complete snapshot its own original folder name on one drive. For example, keep `shims` on the internal drive and `mounting-repeats` on the SSD. Point the commands at their **parent directories**. Repeat `--also` for additional locations. With `EXTRA` set to the second directory, the same manifest hashes, file counts and parent checks apply across both.

```sh
atompile verify artifacts/experiments --also "$EXTRA" --all --index reports/experiments.json
python scripts/index_experiments.py artifacts/experiments --also "$EXTRA" --out runs/check-index.json
python scripts/table_guide.py --experiments artifacts/experiments --also "$EXTRA" --verify
```

The first command checks a full collection. To check the public versions too, use `python scripts/download_experiments.py --all --out artifacts/experiments --also "$EXTRA" --check-hub runs/public-check.json`. With `--also`, this tool checks existing packages and will stop on a missing snapshot. It still retrieves public metadata. The next two commands above are maintainer checks in the checkout. The last needs the [v1 datasets and public manifests](#find-a-table-before-downloading) as well. The [directory lookup](../src/atompile/storage.py) rejects duplicate, missing and linked snapshot directories. It never merges partial copies. Choose just one copy of an edition when keeping a separate backup. For one-off questions, [download only the required tables](../RELEASE.md#download-selected-tables) into a separate directory.

To run the optional offline restoration test across disks, set `ATOMPILE_EXPERIMENTS_EXTRA` to the extra roots, separated like entries on `PATH`. With this setting a missing edition fails the test. The One Tooth data and adapter checks use the same setting. You can keep the data on one disk and the corresponding adapter on another. Give these checks complete snapshots restored with `download_experiments.py`. A few tables downloaded for a worked example do not form a complete snapshot.

```sh
ATOMPILE_EXPERIMENTS_EXTRA="$EXTRA" python -m pytest -q tests/test_research_hub.py tests/test_repair_releases.py
```

### Which repair examples can be combined?

**Count a physical request once.** Several branches replay the same machine with different policies. A launch, a decision and a new request represent different amounts of evidence.

| Dataset | Unit to keep together | Reuse across datasets |
| --- | --- | --- |
| [Rivals](rivals.md) | All lineages and strategies for a trajectory seed | The 120B designer uses two seeds to fit and a third to select an epoch |
| [Repairs](repair-training.md) | A parent and all four proposals in training. All arms of each session index in testing | The first 96 requests include the 120B comparison. The control policies cover all 192 |
| [Edit Credit](repair-credit.md) | Original decision ID when training. Session index when testing | Training changes the labels on Rivals decisions and pairs existing Repairs replies. Tests revisit the first 96 requests |
| [Repair Episodes](repair-training.md#reconstruct-the-two-round-games) | Whole episodes for analysis. Keep both training runs out of evaluation | The first 24 decisions share the original league's history. Exclude rows with a nonempty `shared_id` when appending. Testing uses the other 96 requests |

The [coverage check](../scripts/repair_coverage.py) reads only Parquet tables, with no model weights. It checks that relabeled inputs match their parents and that all policies sharing a request start with the same machine and installation. It also checks that the second proposal starts from the first proposal. Run it with the four complete releases under `artifacts/experiments`, or point `--root` at a directory of [partial downloads](../RELEASE.md#download-selected-tables).

| Folder | Tables needed |
| --- | --- |
| `rivals` | `decisions` train and validation |
| `repairs` and `repair-episodes` | `decisions` train, `sessions` and `edits` test |
| `edit-credit` | `supervision` and `preferences` train, `sessions` and `edits` test |

```sh
python scripts/repair_coverage.py --verify
```

`shared_distinct` counts distinct values held in common. `rows_seen` counts every matching row, including repeats. A build includes both cuts, span, axial offset and register. An installation includes all five continuous settings and the starting tooth. Duty keeps only load and pitch time. A case combines a build with an installation. Prompt comparisons use the exact strings before tokenization. Policies without a text observation contribute to the physical counts only. Even if exact overlaps are absent, two nearby installations can behave alike. The six initial machines are deliberately familiar.

For prescribed speed, [combine the six training tables](rivals.md#train-on-both-gpt-oss-leagues). This separate download needs 4.96 MB. It yields supervised examples and preference pairs with command scores, without reading validation or test data.

For steady input torque, [export Motor League repairs](motor-league.md#export-measured-repairs-and-preferences) separately with `atompile repair-set` and `--torque`. The three training tables with credits take 5.42 MB. They give 396 supervised repairs and 592 preference pairs across 826 distinct prompts. The speed readings, diagnosis and work score change with the drive. The coverage counts below refer to the four prescribed-speed releases.

#### How many requests are distinct?

The [four releases together](../reports/repair-coverage.json) give **2,856 training decisions** after accounting for common rounds and relabeling. They cover 2,755 distinct combinations of machine and installation. Duplicates can carry different actions or labels. The validation seed adds 1,152 decisions on 1,114 distinct cases.

| Training source | Decisions to count | Distinct builds | Distinct installations | Distinct cases |
| --- | ---: | ---: | ---: | ---: |
| Rivals supervision | 2,304 | 1,551 | 987 | 2,217 |
| Repairs self-play | 288 | 64 | 288 | 288 |
| Additional Repair Episodes | 264 | 70 | 264 | 264 |
| Combined after grouping | 2,856 | 1,668 | 1,374 | 2,755 |

**The test changes the installation while reusing known hardware.** All 192 openings use one of six builds seen in training or validation. None of the 192 installations or load and speed pairs is an exact match. Across 4,032 attempts, 3,221 begin with a familiar build. Those attempts include different policies and two consecutive proposals on the same request. Use the request as the unit for comparing policies. Keep all records of the same installation in the same split.

The check uses 147 files totaling **7,803,322 bytes** with licenses and metadata. We verified the result on a fresh anonymous download and again offline. Use the [checkout with the Hub extra](../RELEASE.md#download-selected-tables) so the commands use the published revisions recorded for these four releases.

```sh
python scripts/download_tables.py rivals --table decisions train --table decisions validation --limit-mb 4
python scripts/download_tables.py repairs --table decisions train --table sessions test --table edits test --limit-mb 4
python scripts/download_tables.py edit-credit --table supervision train --table preferences train --table sessions test --table edits test --limit-mb 4
python scripts/download_tables.py repair-episodes --table decisions train --table sessions test --table edits test --limit-mb 4
python scripts/repair_coverage.py --root artifacts/tables --verify
```

### Follow the first repair from prompt to launch

In the first round of [GPT-OSS self-play](repair-training.md), a gear pair overloads its supports on all four starts. All four replies blame clearance. **One still repairs the machine.** You can inspect this decision, including its rejected alternatives, with a C compiler for the optional simulation and no model weights.

With the [Hub dependencies](../RELEASE.md#download-selected-tables) installed, ask for the first row of each training table. This fetches one whole shard per table. The three shards hold 12 decisions, 48 replies and 240 launches. They occupy 919,469 bytes including the shared metadata and credits, counted once.

```sh
for table in decisions replies launches
do
  python scripts/download_tables.py repairs --table "$table" train --take 1 --limit-mb 1
done
```

Join by `id` and `candidate`. Candidate zero is the parent. Read `parent["prompt"]` to see the measurements before any edits. The choice, the diagnosis label and all resulting launches are targets or outcomes. Keep them out of the prompt.

```python
from atompile.snapshot import Snapshot

db = Snapshot("artifacts/tables/repairs",
              sha256="355ea569e1a5dd57588cbfc83d4f6266c315604a4ccf82c8f562d76e8b02771f")

def first(table, n):
    return [row for batch in db.batches(table, "train", take=n)
            for row in batch.to_pylist()]

parent, = first("decisions", 1)
replies = first("replies", 4)
starts = first("launches", 20)
print(parent["id"], parent["choice"], parent["diagnosis"])
for reply in replies:
    assert reply["id"] == parent["id"]
    tests = [r for r in starts if r["id"] == parent["id"]
             and r["candidate"] == reply["candidate"]]
    assert len(tests) == 4
    assert sum(r["admissible"] for r in tests) == reply["passed"]
    print(reply["code"], reply["passed"], reply["grade"], reply["advantage"])
```

| Sampled reply to `league.000.00` | Passed | Score | Advantage |
| --- | ---: | ---: | ---: |
| `005000059000002000` | 1/4 | 0.07269 | −0.16196 |
| `005007020009000000` | 2/4 | 0.11326 | −0.10602 |
| `005000019000003000` | 0/4 | 0.00000 | −0.27511 |
| `005000059005003015` | 4/4 | 0.57683 | +0.54310 |

The [score](repairs.md#six-numbers-for-a-repair) counts failed starts as zero. Advantage subtracts the mean shaped reward of the **other three replies** from this reply's shaped reward. A partial improvement can have negative advantage. The stored probabilities for each successive token apply to that reply's prefix. The four replies are independent attempts on the same parent.

Replay the last command with the [original installation](../examples/briefs/first-repair.json). This executes one edit, so candidate 4 in the dataset becomes edit 1 in the replay.

```sh
nanollm repair runs/first --request examples/briefs/first-repair.json \
    --edits 005000059005003015 --refine --workers 2
```

Our [independent CPU replay](../reports/first-repair.json) reproduced all four passes at 20 fs and 5 fs. With cuts 000/059, separation 81.85 Å, axial offset −0.75 Å and register 15, the score went from 57.683% to 57.651% at the shorter step. This was a sampled training reply on one installation. Use the [reserved sessions](repair-training.md#did-self-play-improve-repairs) to compare trained policies.

### Follow all 24 rounds of self-play

[Explore all 288 decisions](../examples/data/self-play.html). Choose one of the twelve histories. Each bar counts distinct proposed machines, and a dot marks a change of machine. Select a proposal to see its six tokens, the probability of each draw given the preceding tokens and the four measured starts. A reply can diagnose the fault incorrectly and still lead to a useful edit.

For a case where reward and score disagree, choose history **08**, round **24**, or append `#league.023.07-2` to the address. Edit 2 moved the register back one tooth. Its score fell from 14.218% to 14.176% while its training reward rose from 0.14652 to 0.14997. It was the only promotion in this run that reduced the score. The opponent changes the installation for the following decision, so compare proposals **within** a round.

Rebuild it with the training dependencies and [partial downloader](../RELEASE.md#download-selected-tables). The three public tables and provenance occupy 2,605,672 bytes. The [builder](../scripts/workshop/choices.py) checks the motion records, fault labels, reward calculations, sampled action probabilities and continuity between rounds. It preserves every measured command and winner. Display values are rounded. Use the tables for training or analysis.

```sh
python scripts/download_tables.py repairs --table decisions train --table replies train --table launches train --limit-mb 4
python scripts/workshop/choices.py --dataset artifacts/tables/repairs --verify
```

To write a new copy, replace `--verify` with `--out runs/self-play.html`.

### Start from the prompt states

[Cycle Inputs](../cards/cycle-inputs.md) fits in 26.8 MB compressed. The design question and each of its five proposed placements stay together. The features are sufficient to rerun the input side of the [complete-cycle game](robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns) on a CPU. The base model would still be needed to compute states for **new** prompts.

| Split | Gear pairs | Requests per pair | Proposals |
| --- | --- | ---: | ---: |
| Train | B8–B8, P6–P6, S8–S8, S8–S16, S16–S16 | 960 | 24,000 |
| Test | S8–H16, H16–S16, S16–S32 | 32 | 480 |

```python
from atompile.snapshot import Snapshot
from nanollm.gears.cycle_inputs import Inputs

archive = Snapshot("artifacts/experiments/cycle-inputs",
                   sha256="abc1973b815c9457459da74bd7b953343059e0cfcc5b2104579a0592832152f0")
data = Inputs.read(archive, "train")
first = data.requests[0]
print(first.prompt)
print(first.codes, data.hidden[0].shape)
print(data.sha256)
```

For the first B8–B8 request, the model lists `212`, `220`, `221`, `240` and `231` in that order. They passed 26, 27, 24, 20 and 23 short stresses out of 36. The [50 columns](../src/nanollm/gears/screen.py) summarize short tests. Full-cycle targets stay outside this package. Compare the proposal codes as strings, preserving leading zeros.

The `id` links an observation to its five candidate placements. The 4,800 training rows join [Cycle Play](#learn-from-the-five-proposals) one to one. Keep the 96 test rows separate.

The unmodified GPT-OSS-120B produced each 2,880-component final state. The trained placement adapter proposed the five programs. A saved state supports a new output layer. It cannot reproduce a change to an earlier attention layer. The Parquet reader gives float32 values. Checks on the discarded low 16 bits and the two [BF16 hashes](../reports/cycle-inputs.json) confirm an exact round trip for every component, including signed zeros. The Hugging Face streaming example in the card needs only the dataset directory.

With the original boundary manifests, readout, Machines and state exports, use `python scripts/cycle_inputs.py --verify` to check the archive against the source tensors and design questions. Omit `--verify` and use a fresh `--out` path for a separate build.

### Learn from the five proposals

[Cycle Play](https://huggingface.co/datasets/nicktitterton/atompile/tree/cycle-play) occupies 17.4 MB. The [card](../cards/cycle-play.md) explains how to stream it. Each row of `episodes` includes a design question, all five placements, their short checks and four full cycles per placement. This lets you score any choice against any rival without rerunning the simulator. Use `motions` for work, clearance, contact and phase measurements. Join by `token`. The same motion may occur under different support limits, so retain the per-request grades.

The [independent audit](../reports/cycle-play-audit.json) checked all 96,000 grades and 120,000 ordered pairs, including each proposal against itself. Exactly 1,736 of the 4,800 requests offered a placement that passed all four conditions. The top proposal did so on 1,136. These are training counts. Split whole gear pairs and keep identical physical settings together when developing new predictors. A complete cycle uses prescribed drive speed, rigid gear bodies and one of four operating conditions. The [longer torque study](starting-speed.md) tests a different model of shaft motion.

To [fit the three-seed ensemble](robust.md#refit-a-selector-without-running-gpt-oss) in a fresh checkout, install the training and Hub extras. The same two folders suffice for the selector that uses short measurements alone.

```sh
python scripts/download_experiments.py cycle-inputs cycle-play
python scripts/check_league.py artifacts/experiments/cycle-play --sha256 a92971f2337ad3523a2ff1ed1aac27149e7357c5080f05314baa2b49775baf48
python scripts/fit_cycles.py runs/my-screen --branch screen --objective duel
nanollm cycles score runs/my-screen/choices.json
```

### Inspect a mounting

[Gear Screens](https://huggingface.co/datasets/nicktitterton/atompile/tree/screens) compresses a 2.48 GB scan of 8,307,000 static poses into a 7.56 MB download for scoring placements. The [card](../cards/screens.md) shows how to join the two tables on a mounting and how to read units. Join `meshes` by gear pair for the original train, validation and test partitions. The single `grid` split contains all three.

```sh
python scripts/download_experiments.py screens
atompile verify artifacts/experiments/screens --index reports/experiments.json
```

The first completed estimate on the training pairs in file order is instructive. It predicts 80.40% delivery on B8–B8 in the `far` setting with −810 pN nm nominal load. It also predicts **25.38 nN** of peak reaction. A request with a 10 nN support limit would give that estimate zero credit. A direct test is still necessary. Of 151,800 estimates, 55,989 completed, 85,381 collided, 10,263 left the scanned phase range and 167 had no seat.

The two Parquet tables in `examples/drive` are byte-identical to the copies in the download. See [static observations](contact-fields.md#use-the-contact-data) and [approximation errors](fast-turns.md#why-were-the-estimates-too-pessimistic). After [downloading the original scan](contact-fields.md#rebuild-from-the-raw-fields-or-cad), use `python scripts/package_screens.py --verify` to check the [receipt](../reports/screens.json), the source shard list and all 30 mesh and register combinations.

### Read a moving contact

[Open the motion comparison](../examples/contacts/moving.html) or use the [data card](../cards/moving-contacts.md) with Hugging Face Datasets. The supplement traces each observation to one of 2,504 parent frames, two contacts per frame. Repeated coordinates share a `geometry`. For a selected H on a neutral C27H30 fragment, choose the lowest energy among staying still, moving 0.01 Å away from the bushing carbon or moving 0.01 Å toward it. The method is part of the question. Changing the method can reverse the answer.

```python
import json
from pathlib import Path
from atompile.snapshot import Snapshot

folder = Path("artifacts/experiments/moving-contacts")
entry = json.loads(Path("reports/experiments.json").read_text())["snapshots"][folder.name]
data = Snapshot(folder, sha256=entry["sha256"])

def rows(table):
    for b in data.batches(table, "diagnostic", batch_size=128):
        yield from b.to_pylist()

site = next(r for r in rows("motion") if r["observation"] == 4803)
for q in rows("questions"):
    if q["geometry"] == site["geometry"]:
        print(q["method"], q["choice"], q["away_delta_ev"], q["toward_delta_ev"])
```

On [observation 4803](../examples/contacts/moving.html#4803-10), AIREBO prefers staying, GFN2-xTB prefers moving toward the bushing and PBE-D3(BJ) prefers moving away. Use `measurements` to inspect incomplete calculations. All four failed PBE points remain there. The questions only contain complete comparisons. Of 9,822 rows, 9,458 have distinct rounded prompts. Identical prompts have identical labels in this build. These are related observations from one mechanical family. Keep the [diagnostic interpretation](contacts.md#what-changed-as-the-gears-turned).

## Install just the reader

The wheel includes the [table index and download commands](#find-a-table-before-downloading), source catalog, complete object lock, v1 selection, four dataset cards, a measured drive preview, an [eight-neighbor CPU designer](library.md#build-a-gear-pair-from-nearby-training-examples) and a [two-gear demonstration](../examples/drive/README.md#try-your-own-tooth-cuts). It requires Python 3.11 through 3.13. To try it in an empty workspace, run these commands once from the checkout.

```sh
uv build --wheel
uv venv artifacts/reader
uv pip install --python artifacts/reader/bin/python dist/nanollm-1.0.0-py3-none-any.whl 'huggingface-hub>=1,<3'
. artifacts/reader/bin/activate
mkdir -p artifacts/reader/work
cd artifacts/reader/work
atompile list --v1
atompile list --v1 qm9-density --objects
```

If you already have the wheel, start with the second command and substitute its path on the third. The Hub client is only needed to download missing files from the published datasets. No account, token, Torch or Datasets package is required. Run `atompile find` to search offline, `atompile download` to restore rows from the pinned release and `atompile inspect` to read them. Use the [Python interface](permanent.md#check-the-headline-numbers-in-python) to reproduce the main comparison directly from 2.2 MB of data.

This installation can fetch and process input files, stream a local snapshot and derive new editions without Torch. The full datasets and model weights stay separate. Install the [`rl` extra](../examples/drive/README.md#gymnasium-and-pettingzoo) for a 168-request demonstration with Gymnasium and PettingZoo. With a C11 compiler, the installed `nanollm demo first` command also simulates two geared assemblies offline. Use the full [developer environment](../README.md#try-it) for the training scripts, full simulator and tests.

The four input commands `list`, `fetch`, `build` and `status` all accept `--v1` in place of `--selection sources/v1.json`. Without a selection they address the larger catalog. To work with an explicitly changed catalog, supply `atompile --sources path/to/lock list`. A selection must match that catalog. Fetch and build still use the current working directory for their outputs. Return to the checkout before running scripts from this guide.

## Read a few rows before copying everything

The [reader](../src/atompile/snapshot.py) works with the full dataset or any of its four smaller editions. Use the [partial downloader](../RELEASE.md#download-selected-tables) to obtain selected rows and credits with no account, or start with just `manifest.json` in the destination directory. These commands list configurations, splits, row counts, file counts and compressed sizes, then identify the exact files for one sample. Pass `--sha256` with a trusted manifest digest to check that the list belongs to the dataset you expect.

```sh
D=artifacts/snapshots/v1/atompile
atompile inspect "$D"
atompile inspect "$D" tasks_aligned
atompile inspect "$D" tasks_aligned train --offset 24997 --take 7 --files
```

Keep the paths relative to `$D` when copying those files. The example spans three questions in `0000.parquet` and four in `0001.parquet`, about 7.24 MB for both files. Once they are in place, the following checks the first file's schema, then reads just three columns from the requested rows as JSON Lines.

```sh
atompile inspect "$D" tasks_aligned train --schema
atompile inspect "$D" tasks_aligned train --offset 24997 --take 7 --columns source task prompt
```

Rows start at zero and follow lexicographic filename order within one configuration and split. A range stops at the end of the split. For Python, each batch is an Arrow `RecordBatch`. Omit `take` to stream the whole split.

```python
from atompile.snapshot import Snapshot

data = Snapshot("artifacts/snapshots/v1/atompile")
for batch in data.batches("tasks_aligned", "train", columns=["source", "task", "prompt"],
                          offset=24997, take=7):
    print(batch.to_pylist())
```

Both readers verify the byte count, SHA-256 and row count of each opened file. Listing tables and planning a copy require only the manifest. Use [full verification](#verify-a-single-copy) to check every file. Reading a raw table preserves all upstream values, including the original ANI-2x order. For model inputs use [aligned force batches](#stream-structures-for-training) or the [carbon edition](#train-on-carbon-sites-and-forces).

## Verify a single copy

For the [v1 snapshots](../reports/snapshots.json), the installed reader includes the expected hashes and sizes of all five datasets and seven adapters. Obtain the reader from a trusted copy of the project. Choose one of the following checks.

```sh
atompile verify artifacts/snapshots/v1/nanollm-motor --v1
atompile verify artifacts/snapshots/v1/machines --v1
atompile verify artifacts/snapshots/v1 --all --v1
```

Use one folder for a single copy, or their common parent for `--all`. The wheel includes the index only. These commands run offline and require the indicated folders on disk. The checks apply to the exact v1 files. A fresh build can produce the same values with different file hashes, for example when a library changes Parquet encoding.

Each dataset and adapter is a separate directory. To check one with just the reader, take its expected manifest SHA-256 from a trusted project record. For example, the placement adapter can be checked independently of AtomPile and the base model.

```sh
atompile verify artifacts/snapshots/v1/nanollm \
    --sha256 8edff3e6dd65f11f62326ced5520f54f0c6a216572d5822b43fb3350fc8f5d9e
```

The result includes 23 files and 63,384,405 bytes, counting the manifest itself. A complete copy has every listed file, matching SHA-256 values, the correct README and no other files. Point this check at a clean, unpacked directory with regular files. Keep caches, reports and symlinks outside it.

A maintainer can create a compact index after the [combined model check](training.md#match-model-snapshots-to-atompile) and the four edition builds. The [index builder](../scripts/index_snapshots.py) rechecks the seven adapters and five datasets. Each derivative must cite the exact same parent as the adapters' dataset check. Logical sizes count each separate copy even when hard links share storage.

```sh
python scripts/index_snapshots.py
atompile verify artifacts/snapshots/v1/carbon --index reports/snapshots.json
atompile verify artifacts/snapshots/v1 --all --index reports/snapshots.json
```

Keep the trusted index separately. `--index` finds the entry by its manifest digest, so copies may be renamed or moved. Checking one folder neither reads nor requires the others.

After copying the whole collection, use the last command with the original folder names. It hashes each of the twelve snapshots, checks the four edition manifests against their common parent, and verifies the total file and byte counts. The totals count each named file, even when two files share the same disk storage. This runs offline with the installed reader, without the checkout, Torch or the original source data. For schema, split membership and Hugging Face compatibility, also run [the dataset checks](#read-a-snapshot).

## Build and verify

From the checkout in the activated environment, try a four-source build first. The four inputs total **62,323,454 bytes**. The limits are decimal GB. Fetch checks the full request before writing and can resume interrupted downloads. Every raw object must match the upstream digest before it contributes any frames.

Use a fresh output directory. The source names restrict the inventory and questions even on a machine holding the full corpus. This example keeps the audit, index, questions and resulting dataset separate from v1.

```sh
demo=artifacts/examples/four-sources
atompile fetch carbon-gap graphene-adatoms graphene-qmc jarvis-layers --max-gb 0.07 --reserve-gb 2
atompile build carbon-gap graphene-adatoms graphene-qmc jarvis-layers --reserve-gb 2
atompile status carbon-gap graphene-adatoms graphene-qmc jarvis-layers --verify
python scripts/audit.py carbon-gap graphene-adatoms graphene-qmc jarvis-layers \
    --out "$demo/inventory" --rehash --require-views --require-all
python scripts/geometry_index.py --inventory "$demo/inventory" --dest "$demo/index" --reserve-gb 2
python scripts/curriculum.py carbon-gap graphene-adatoms graphene-qmc jarvis-layers \
    --output "$demo/tasks" --report "$demo/tasks.json"
python scripts/package_release.py "$demo/atompile" --inventory "$demo/inventory" \
    --tasks "$demo/tasks" --task-report "$demo/tasks.json" --geometry-index "$demo/index"
python scripts/check_release.py "$demo/atompile"
atompile extract "$demo/atompile" "$demo/sample" --per-source 4 --seed 1900 --split train --extxyz
```

Expect 23,729 physical frames and 23,350 distinct geometries. The `pool` contains 23,654 frames. The 75 `graphene-qmc` frames stay in `audit`. The three other sources contribute 22,608 training questions, 513 validation questions and 462 test questions after removing four repeats. The [carbon-only example](../README.md#try-it) has a single reduced composition. All 17,234 of its questions go into training.

This example exercises the grouped splits. Only two force questions land in its test set, so use it for verifying a pipeline. Open `sample/frames.extxyz` for 12 different training geometries. This copy has the original `tasks` and no ANI-2x. The [complete edition](#assemble-the-complete-edition) carries the corrected `tasks_aligned` and a much wider range of compositions.

An audit without source names lists every locked input including absences. The `--require-views` flag checks that downloaded frame sources have normalized tables. Add `--require-all` only to check a complete mirror of the selected sources. The Moore archive is a CAD reference. Its structural view comes from `nanollm build reference`. The source lock can be refreshed in a separate folder and reviewed before substitution.

#### Compare two independent builds

Use the SHA-256 printed when you packaged your copy. Supply the original trusted digest when verifying a copy of somebody else's snapshot. To check the four-source answers against the [reference run](../reports/question-demo.json), set `SHA` to your own recorded digest and run

```sh
python scripts/check_questions.py "$demo/atompile" --sha256 "$SHA" \
    --compare reports/question-demo.json --report "$demo/replayed.json"
```

This reconstructs each answer from the physical rows, rejects repeated prompts and checks the reduced-composition split. The comparison uses the ordered prompt IDs and answers, task counts and source coverage. Each ID includes the printed menu. Keep the two report paths separate.

The Mac and Spark rebuilt the example from the four input objects. All 23,583 prompt texts, menus, split assignments and answers matched in order. The separately computed details for 491 angle questions differed by at most 1.93 × 10⁻¹¹ degrees. Those digits changed the Parquet file hashes. Use `atompile verify` to test for a byte-identical copy and `--compare` to check the questions in a new build.

### Choose original files by size

Save [the source picker](../examples/data/inputs.html) to disk and open it in a browser. On GitHub use **Download raw file**. All 2,404 file records, credits and sizes are in the page. The **Small sample** button selects the four inputs of the [62 MB example](#build-and-verify). **Carbon** selects 14 files totaling 1,433,609,790 bytes. A source name opens its files. You can keep any subset, even a single archive.

Enter your available space in decimal GB to see whether your selection fits with a 40 GB reserve. For example, fetching all originals into an empty folder with 2,000 GB free would leave you 308.44 GB short of that target. The estimate covers the transfer and reserve. Building and unpacking can require additional working space.

**Save inputs.json** writes a list of file identities. **Credits & hashes** saves the original URL, revision, license, citation, size and SHA-256 for each entry. Neither button fetches the raw files. The two partial sources are restricted to the exact 43 files used in v1. Keep the citations and check each source's terms before reuse.

With the [1.0 reader](#install-just-the-reader), inspect the saved selection locally.

```sh
atompile list --selection inputs.json --objects
```

The page prints a fetch command with a byte limit for the current selection. The command looks up URLs in AtomPile’s bundled catalog and rejects a changed selection. A new selection can change the resulting tables. The counts on the page describe the original v1 build. The science training counts shown under a source cover the whole source in v1.

In a checkout, run `python scripts/input_guide.py` to check the [page receipt](../reports/input-guide.json), all file identities and source totals offline. Add `--inventory artifacts/inventory/objects.parquet` to reproduce it against the original audit. The [browser check](../scripts/check_input_guide.py) passes ten saved lists to the CLI with networking disabled.

### Reproduce the audited subset

The two partial collections use objects from both ends of their lists. A per-source count alone cannot recover them. The [selection](../sources/v1.json) binds the original catalog and selected object identities. It contains no replacement URLs. It also appears in the snapshot at `provenance/selection.json`. Check the selection without downloading anything.

```sh
atompile list --selection sources/v1.json
atompile list qm9-density mp-phonons --selection sources/v1.json --objects
```

For a full repeat, use a clean data tree with sufficient space for 2.268 TB of inputs, the decoded tables and any scratch files. Use the same selection with `fetch`, `status` and `build`. Add individual names to restrict the download further. The fetch ceiling is a bound on new payload bytes. The reserve is additional free disk space. Normalizing a whole selection leaves the Moore archive to the CAD reader.

```sh
atompile fetch --selection sources/v1.json --max-gb 2269 --reserve-gb 150 --jobs 3
atompile build --selection sources/v1.json --reserve-gb 100 --workers 4
nanollm build reference
python scripts/audit.py --out artifacts/inventory --rehash --require-views
```

For the machine edition, include `--machines --briefs .local/trial` when packaging. Construct the mechanical tables before freezing design prompts. A set of labels is only meaningful for the corresponding physical simulator and geometry grid. The staging process links large Parquet files where possible and copies metadata. Replace source Parquet files atomically. In-place editing also modifies linked snapshots. The client check hashes every file, checks the list of data configurations and opens a record in every split offline.

### Assemble the complete edition

When all the derived studies are ready, use the [v1 recipe](../src/atompile/v1.py). Run the following at the repository root. Choose a fresh path for the first command that writes a dataset. The earlier small build can live in a different directory.

```sh
python scripts/stage_v1.py --missing
python scripts/stage_v1.py artifacts/snapshots/v1/atompile
python scripts/check_release.py artifacts/snapshots/v1/atompile
```

`--missing` checks the presence of required input locations. It does not read any training or evaluation examples. The build combines the physical inventory, label corrections, exact model inputs, simulator studies and seven flexible-motion studies. The selection must agree with `sources/v1.json`. Source and geometry totals must agree with [the audit](../reports/atompile.json). The final directory appears only after these checks pass. Retain the printed SHA-256 of `manifest.json` separately from the snapshot.

The offline reader accepts `--sha256` with that digest. It hashes every listed payload, checks the Parquet schema and number of rows in each shard, validates every stored `split` label against its documented source partition, rejects extra Parquet files in `data/` and streams the first record from each configuration and split through Datasets. This checks packaging and access. The separate [bundle verification](training.md#match-model-snapshots-to-atompile) also links the trained adapters to their actual prompt files.

The v1 dataset contains **98 configurations with 190 configuration and split combinations**. Its [manifest, card and 5,004 payloads](../reports/snapshots.json) occupy 42,847,694,600 bytes. The row counts per split appear under `dataset.counts` in the [combined check](../reports/v1.json). Configurations include indexes, views of earlier observations and multiple calculations on the same geometry. Do not sum across configurations to estimate the number of structures.

The Mac and Spark independently built the [machine](../reports/machines.json), [carbon](../reports/carbon.json), [supervised](../reports/sft.json) and [preference](../reports/preferences.json) editions from this same snapshot. All 322 files matched, including each manifest and dataset card.

### Train on carbon sites and forces

The [carbon edition](../cards/carbon.md) collects **2,073,047 structures** with site forces from 34 sources. These structures contain carbon, may contain hydrogen and contain no other elements. The tables are small enough to use independently, about 3.1 GB. The full dataset also supports `frame_batches(..., required=("forces",), carbon_only=True)` for the same selection.

| Split | Structures | Site forces | Periodic | With energy |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,612,398 | 89,756,235 | 482,724 | 1,497,199 |
| Validation | 94,194 | 9,243,749 | 66,730 | 94,194 |
| Test | 355,321 | 8,097,947 | 17,148 | 355,321 |
| Audit | 11,134 | 2,764,936 | 0 | 11,134 |

All **109,862,867 force vectors** have coordinates and element numbers. Of 151,240 ANI-2x frames, 40,939 required a change above the [alignment threshold](#independent-alignment-with-the-authors-archive). The edition uses the author vectors throughout that source. The torque diagnostic flagged four nonperiodic structures, all from OMol25. These remain in the dataset. Lack of a flag cannot establish correctness.

Use `source`, `method` and the collection metadata to choose compatible labels. For example, `carbon-gardner` contributes 115,199 rows with forces and no energy label. A single energy regressor that assumes a common reference across all collections is inappropriate. The 357 training, 37 validation and 30 test composition groups are disjoint. Keep both MD22 trajectories separate for [independent testing](training.md#transfer-to-two-moving-carbon-systems).

```sh
base=artifacts/snapshots/v1
atompile carbon "$base/atompile" "$base/carbon" --sha256 "$PARENT_SHA" --report reports/carbon.json
python scripts/check_release.py "$base/carbon" --sha256 "$CARBON_SHA"
python scripts/check_carbon.py "$base/carbon" --parent "$base/atompile" \
  --parent-sha256 "$PARENT_SHA" --sha256 "$CARBON_SHA" --report reports/carbon-audit.json
```

The first command prints the digest to use for `CARBON_SHA`. It selects by composition, recomputes each geometry key from the stored positions and checks every assigned force vector. The [independent audit](../reports/carbon-audit.json) in the last command selects by site number across **all 29,805,485 force-bearing frames**. It compares every output column and checks the per-source, composition and split counts. Large force and motion tables stay in the original collection. For macOS, the release check finishes reading the first shard in each split to avoid hanging when a [partially read Arrow fragment closes](https://github.com/apache/arrow/issues/45214).

For a worked example, [fit all 32,116,391 training hydrogen vectors](hydrogen.md#reproduce-the-control) and check the result on 5,110,059 test sites and 392,264 reserved sites. The [error by collection](../reports/hydrogen-evaluation.csv) illustrates how much a test average can depend on the source mixture. The [command-line example](hydrogen.md#try-a-site) reads a single XYZ and the saved coefficients without loading the dataset.

### Does the force data include the same contacts as the gears?

A compressed hydrogen between two carbons on one gear was [hard for the simulator](contacts.md#inspect-a-site). A collection can have many carbon and hydrogen atoms and still lack this particular neighborhood. We fixed a [coverage test](../configs/contact-coverage.json) to measure the gap.

Use both hydrogen sites, H15558 and H15703, from both the compressed and opened preparations. At each site take the nearest and second-nearest carbon and measure all three edges of this triangle. Look for the same shape across all hydrogen sites in the carbon edition. Count a match when **each edge differs by at most 0.05 Å**. Also report 0.02 and 0.10 Å. These tolerances describe a local geometry. They are not force tolerances or criteria for chemical bonds.

Include periodic images exactly where the crystal has periodic boundaries. A 2.5 Å search radius covers every possible match because even the largest reference H–C distance plus 0.10 Å is under 1.88 Å. Keep hydrogen sites with fewer than two carbons in range in the denominator. Order carbon neighbors by distance rounded to 10⁻⁶ Å, then site index and lattice translation. Round each triangle edge to the same precision before comparison. Count hydrogen sites where second and third place differ by at most 10⁻⁵ Å separately. In the open structure the second carbon is a different site, so matching the open triangle does not require a bushing.

Keep train, validation, test and reserved trajectories separate. Count original occurrences, including repeated calculations. Show how many distinct frames supplied matches and which sources they came from. Among the sites with two carbons in range, retain the closest example for each reference in each source and split, with its row number and atom indices. Check those matches and the first, middle and last hydrogen-bearing frames of each source and split with an independent implementation. The selection uses geometry alone. A close match does not show that the rest of the gear, the electronic method or its force is similar.

#### What the search found

**Only 57 of the 32,116,391 training hydrogen sites match either compressed contact.** Those 57 rows refer to 56 distinct ordered geometries. The two reference sites differ by less than 0.002 Å on all three edges in the compressed preparation. Some sites match both, so adding their columns would double count most of the examples.

| Carbon split | Hydrogen sites | Compressed H15558 | Compressed H15703 | Either compressed | Either opened |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 32,116,391 | 55 | 56 | 57 | 2,389 |
| Validation | 4,110,125 | 4 | 4 | 4 | 21 |
| Test | 5,110,059 | 5 | 5 | 5 | 420 |
| Reserved MD22 | 392,264 | 0 | 0 | 0 | 0 |

OMol25 supplied 46 of the 57 compressed examples, the collisions collection supplied seven and three OMat24 sources supplied four. **None of the 59,989 geometries used in the v1 science fits matched either compressed triangle.** Two matched the open triangles. Both supported population questions. Neither placed the matching H at the center of a local force prompt. This join uses the complete ordered geometry key. [The wider search](#what-changes-when-other-elements-are-allowed) includes other elements. Neither join can establish what the base model saw in pretraining.

| Training sites | Tolerance 0.02 Å | 0.05 Å | 0.10 Å |
| --- | ---: | ---: | ---: |
| H15558 compressed | 3 | 55 | 1,545 |
| H15558 opened | 43 | 2,385 | 16,544 |
| H15703 compressed | 3 | 56 | 1,571 |
| H15703 opened | 40 | 2,374 | 16,475 |

The answer is sensitive to the distance tolerance. Just requiring two carbon neighbors within 1.65 Å admits 77,751 training sites. The three-edge test also constrains the angle. In the [source table](../reports/contact-coverage.csv), suffixes `020`, `050` and `100` give the tolerance in thousandths of an Å. `_frames` counts source rows with a match. `_ties` counts matches with a near tie for second among the carbons in range. The [full census](../reports/contact-coverage.json) covers 41,728,839 hydrogen sites including 24,879,288 with periodic boundaries.

#### Find a specific contact

The [site index](../reports/contact-sites.csv) lists all 2,896 matches across the splits at the primary tolerance. The row and site numbers start at zero. `i1,j1,k1` and `i2,j2,k2` specify periodic images in units of the three cell vectors. `h_c1`, `h_c2`, `c1_c2` and `h_c3` are distances in millionths of an Å. The last distance is −1 when there is no third carbon in range. Each reference column contains the largest edge error in those units. Smaller is closer.

To read the closest training example to the compressed H15558, this code opens one shard in AtomPile Carbon. Its hydrogen is site 71 of row 1,136,983. It has carbon neighbors at 1.161752 and 1.313937 Å. Their separation is 2.344449 Å.

```python
import csv
from atompile.snapshot import Snapshot

with open("reports/contact-sites.csv", newline="") as stream:
    rows = (r for r in csv.DictReader(stream) if r["split"] == "train")
    hit = min(rows, key=lambda r: int(r["h15558-2-damped"]))
data = Snapshot("artifacts/snapshots/v1/carbon")
batch, = data.batches("carbon_forces", "train", offset=int(hit["row"]), take=1)
frame, = batch.to_pylist()
h = int(hit["hydrogen"])
assert frame["geometry_sha256"] == hit["geometry_sha256"]
assert frame["atomic_numbers"][h] == 1
print(frame["source"], frame["method"], frame["formula"], h)
print(frame["positions_angstrom"][h], frame["forces_ev_a"][h])
```

The [audit](../reports/contact-sites.json) checked all 2,896 matches, the 224 closest examples and the additional sampled frames with ASE. The selections overlap. All 39,033 hydrogen sites in 3,133 frames agreed, including 174 periodic frames. A separate build of the scanner on the Spark gave byte-identical tables and digests with a different batch size.

To reproduce the counts, use the developer environment with ASE and a C11 compiler. Run the first command with the carbon snapshot. The second command verifies its scan against the version in the checkout and writes the index. Omit `--parent` to skip the join to model training.

```sh
base=artifacts/snapshots/v1
python scripts/contact_coverage.py "$base/carbon" --out artifacts/contact-audit
python scripts/contact_sites.py "$base/carbon" --parent "$base/atompile" --out artifacts/contact-audit
```

#### Train on the contact sites

The **3.77 MB** experimental supplement in `artifacts/experiments/contact-training` contains **only training rows**. Its [card](../cards/contact-training.md) has a complete loading example. Each question uses the same six directions and geometry-defined local axes as the [force adapter](training.md#local-force-study).

| Table | Records | Contents |
| --- | ---: | --- |
| `frames` | 2,445 | All 44,319 positions, element numbers and corresponding forces, plus carbon source fields |
| `sites` | 2,446 | Hydrogen index, periodic images, local basis, force projections, triangle errors and inclusion decision |
| `supervised` | 2,141 | One conversation per selected prompt, including all 57 compressed cases |

The [export](../reports/contact-training.json) kept every matched frame and withheld 227 ANI-2x questions under the original force policy. Another 21 directions were ambiguous and 57 prompts were duplicates. The two nearest carbons appear among the eight displayed neighbors in all 2,446 examples. For 54 of the 57 compressed sites they also occupy the first two positions.

**A similar triangle does not determine a force direction.** In 46 compressed cases the hydrogen force has a component away from the second carbon. In 11 it points toward that carbon. More distant atoms, electronic state and method vary across cases. Answering D (−y) every time gets 1,378 of 2,141 training prompts right. Check performance by direction and preparation. The [ASE audit](../reports/contact-training-audit.json) verified the evidence against Carbon, recovered the local coordinates and checked every answer.

```sh
src=artifacts/snapshots/v1/carbon
out=artifacts/rebuilt-contact-training
python scripts/contact_training.py "$src" "$out" --report artifacts/rebuilt-contact.json
pin=$(python -c 'import json; print(json.load(open("artifacts/rebuilt-contact.json"))["sha256"])')
python scripts/check_contact_training.py "$out" --carbon "$src" --sha256 "$pin"
python scripts/check_release.py "$out" --sha256 "$pin"
```

The builder uses the checked site index. Recomputing the census is optional. Both hosts produced the same manifest hash, `a0370b765f23951e19f6ad9bfefce020afcf19f5e80e2499471117d5c59b9c63`. Different Arrow versions can require a fresh audit. Keep these examples together with other uses of the same geometry when defining new splits.

### What changes when other elements are allowed?

The [full search](../reports/wider-contacts.json) starts from the 29,805,485 structures with forces in the main frame stream. Of their 293,221,731 hydrogen sites, 41,728,839 belong to Carbon. Another 243,629,550 are in structures containing carbon and at least one other element besides hydrogen. The remaining 7,863,342 are in structures with no carbon. These counts preserve repeated measurements. The separate mobile-gear trajectories and capped fragments are diagnostic tables.

| Additional sites in structures with other elements | Hydrogen sites | Either compressed | Either opened | Compressed with only C and H shown | Compressed with only C and H inside 5 Å |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 202,900,651 | 225 | 5,267 | 102 | 3 |
| Validation | 20,041,957 | 22 | 720 | 13 | 0 |
| Test | 20,686,942 | 27 | 323 | 15 | 0 |
| Audit | 0 | 0 | 0 | 0 | 0 |

The [breakdown by source](../reports/wider-contacts.csv) counts sites where both reference carbons would be visible in the force prompt, which shows at most eight neighbors. The last column also requires no other element within 5 Å of the hydrogen. The three remaining training sites come from OC25 and OMol25. Two have a force component pointing away from the second carbon and one points toward it.

The three-edge search now finds **282 compressed and 7,656 opened matches** across all 241,318,433 training hydrogen sites with forces. In the original science fits, none of the backing structures contain a compressed match. Four additional opened hits appear when joining the wider search to the training prompts. One appears as a neighbor in a local force question. None are the central atom of a force question.

#### How close is the rest of the neighborhood?

Keep the same 0.05 Å threshold and check the eight nearest neighbors shown in the [local force prompt](contacts.md#inspect-a-site). Each compressed reference has seven carbons and one hydrogen in this window. Each opened one has five carbons and three hydrogens. All eight are original gear atoms. The first column counts sites matching that particular triangle, so these rows overlap.

| Training reference | Three edges match | All eight available | Same element counts | All eight radii match | Best maximum error across 36 distances |
| --- | ---: | ---: | ---: | ---: | ---: |
| H15558 compressed | 277 | 274 | 6 | 0 | 1.328 Å |
| H15703 compressed | 277 | 274 | 6 | 0 | 1.334 Å |
| H15558 opened | 7,640 | 7,580 | 960 | 0 | 1.157 Å |
| H15703 opened | 7,582 | 7,527 | 951 | 0 | 1.157 Å |

For each candidate with matching element counts, sort the eight distances from the central hydrogen separately by element. Even this test removes all candidates. The last column also considers the 28 distances between neighbors. Try every assignment of neighbors to reference sites of the same element, keep the center fixed, and minimize the largest absolute distance change. Pairwise distances allow rotations and reflections. The [nearest examples](../reports/contact-shells.json) include all 36 distances in integer millionths of an ångström in upper-triangle order starting at the center.

This comparison measures the local geometry of the matched training examples. The materials and calculations are diverse. A missing match gives a reason to collect more machine data. It cannot tell us how well a pretrained model generalizes to a new geometry.

To repeat the search, build the [contact training supplement](#train-on-the-contact-sites) first and install the ASE extra. These steps keep the original splits and check the Carbon observations independently. Molecular contacts are checked against a direct NumPy calculation. For periodic structures ASE verifies the neighbor indices and lattice shifts.

```sh
parent=artifacts/snapshots/v1/atompile
mixed=artifacts/rebuilt-wider
python scripts/wider_contacts.py "$parent" --out "$mixed"
python scripts/contact_context.py "$parent" "$mixed" --out "$mixed"
cmp "$mixed/wider-contacts.json" reports/wider-contacts.json
python scripts/contact_shells.py artifacts/rebuilt-contact-training "$mixed" --out artifacts/rebuilt-shells.json
cmp artifacts/rebuilt-shells.json reports/contact-shells.json
```

Each split directory holds the complete matching structures, site addresses and a context CSV. The split CSV gives the parent `lock_id`, `frame_row` and site indices. Its zero-based `ordinal` selects the row of the local Parquet file. For Carbon use the row in the Carbon split. The reader verifies the supplemental training manifest against the [two-host build](../reports/contact-training.json).

### Use AtomPile with ASE

The optional [Atomic Simulation Environment](https://docs.ase-lib.org/ase/atoms.html) reader exposes coordinates and recorded labels as `Atoms`. Use the [wheel](#install-just-the-reader) with `[ase]` or add `--extra ase` to the project sync command. The example below needs the carbon snapshot, a small Python environment and no model weights.

```sh
uv venv artifacts/ase-reader
uv pip install --python artifacts/ase-reader/bin/python 'dist/nanollm-1.0.0-py3-none-any.whl[ase]'
. artifacts/ase-reader/bin/activate
```

```python
from atompile.ase import iter_atoms
from atompile.snapshot import Snapshot
from ase.io import write

pile = Snapshot("artifacts/snapshots/v1/carbon")
batches = pile.batches("carbon_forces", "train", take=5)
images = list(iter_atoms(batches))
for a in images:
    print(a.info["source"], a.info["method"], a.get_chemical_formula())
    print(a.get_forces()[0], a.calc.results.get("energy"))
write("five-structures.traj", images)
```

The [conversion](../src/atompile/ase.py) also accepts complete [`frame_batches`](#stream-structures-for-training) from the parent dataset. It rechecks the geometry key and force provenance. It keeps site order, cell vectors and boundary flags. Look in `atoms.info` for `split`, `source`, `method`, `lock_id`, `frame_row` and, when forces are available, `force_origin`. For corrected ANI-2x, `force_discrepancy` records the earlier disagreement.

Energies are in eV and forces in eV/Å. A single-point calculator supplies only the available labels at the recorded geometry. Changing the positions invalidates them. With neither label, `atoms.calc` is `None`. Stress, site charges and mobility masks stay in Parquet. The conversion leaves forces unconstrained. Never substitute zero for an absent energy.

To check a copy, run `python scripts/check_ase.py artifacts/snapshots/v1/carbon --sha256 "$CARBON_SHA"`. It samples one record per distinct combination of split, source, boundary flags, energy availability, ANI-2x discrepancy and residual flag. It writes and rereads ASE trajectories and compares the metadata, positions, cells, elements and available labels exactly.

The [ASE check](../reports/ase.json) reconstructed 76 examples from all 34 carbon sources, with 4,364 atoms. The sample includes 52 periodic structures, three changed ANI force mappings and one flagged force residual. It exercises all four splits. The complete [carbon counts](../reports/carbon.json) come from the full build.

### Recover the gears behind a repair

A six-token edit is short. The machine it describes can have over 16,000 atoms. [Repairs](repair-training.md#replay-the-data-without-a-gpu), [Repair Episodes](repair-training.md#reconstruct-the-two-round-games) and [Rivals](rivals.md) store the 88 part drawings once per dataset, along with the measured starting geometry of each seated launch. The [ASE reader](../src/atompile/ase.py) assembles the machine in world coordinates with the measured phase, initial tooth and installation errors. You need the `ase` extra and no training dependencies.

Set `REPAIRS` to the digest of the Repairs manifest. Reuse the drawing inventory across launches. The following code writes an extended XYZ and a zero-based bond list for a seated start. For [Fixed Gears](permanent.md#use-the-machine-in-another-study), pass that dataset and its digest, and replace `"launches", "train"` with `"measurements", "test"`. For the selected 120B repairs use `"trials", "test"`.

```python
import os
import numpy as np
from ase.io import write
from atompile.ase import gear_start
from atompile.snapshot import Snapshot
from nanollm.rival.drawings import Drawings

db = Snapshot("artifacts/experiments/repairs", sha256=os.environ["REPAIRS"])
library = Drawings.open(db)
rows = (r for batch in db.batches("launches", "train") for r in batch.to_pylist())
row = next(r for r in rows if r["status"] != "unseated")
atoms, bonds = gear_start(library, row)
print(atoms.info["id"], atoms.info["case"], len(atoms), len(bonds))
write("start.extxyz", atoms)
np.save("bonds.npy", bonds, allow_pickle=False)
```

The eight-tooth driver comes first. `atoms.arrays["component"]` and `atoms.arrays["site"]` identify the rotor and local site index, including any added hydrogen caps. Index `atoms.positions` directly with `bonds` to get both ends of each bond. The pose has no velocity or single-point calculator attached. A launch that slipped or collided can still have a valid **starting** pose. An unseated attempt cannot.

A wheel installed without Torch, Transformers or Datasets recovered all 5,760 starts from the uninterrupted training league. Of those launches, 5,690 reached the end, 60 collided and 10 slipped. Completion alone does not imply a pass. Use `admissible` and `failed` in the measurement row.

### Read the right-angle gears with ASE

A force on a constrained atom can be large. Dropping it would change the net reaction. Both readers below attach **single-point observations** and keep restraint masks as arrays. There is no active constraint in the returned ASE objects. Use the [support definitions](bevel-flex.md#what-moves) to select atoms. The independent force fields and the moving shafts have different table layouts.

Use [Bevel Flex](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-flex) for the relaxation endpoints and their shared starting poses. The reader recovered 1,153 structures in the original site order. All 1,149 measured force fields and potential energies matched the source arrays. Four poses have positions alone because a contact exclusion prevented the calculation. They have no calculator attached.

```python
from pathlib import Path
import json
from atompile.ase import iter_bevel_forces
from atompile.snapshot import Snapshot

def open_study(name):
    receipt = json.loads(Path(f"reports/{name}-dataset.json").read_bytes())
    return Snapshot(Path("artifacts/experiments") / name, sha256=receipt["sha256"])

for atoms in iter_bevel_forces(open_study("bevel-flex"), take=3):
    print(atoms.info["state_id"], atoms.info["support"])
    if atoms.calc is None:
        continue
    output = (atoms.arrays["component"] == "gear_b") | (atoms.arrays["component"] == "tube_b")
    print(atoms.get_potential_energy(), atoms.get_forces()[output].sum(axis=0))
```

The vector sum is in eV/Å. Support masks are `fixed_anchors` and `fixed_tubes`. On [Bevel Forces](bevel-forces.md#read-the-paired-force-fields), add `member=0` through `member=3` for the energy, partial charges and forces from one AIMNet2 member. Compare `state_id` and positions when pairing it with AIREBO. The four models extrapolate well beyond their reported molecular size range. Never subtract absolute energies across the two methods.

For [Bevel Launch or Bevel Pitch](bevel-launch.md#follow-one-shaft-through-the-frames), specify a complete run. The reader sets the atomic masses and converts velocities in Å/ps to [ASE time units](https://docs.ase-lib.org/ase/units.html). Each frame carries its step, time in ps, source manifest and masks for the two shaft ends, stationary tube sites and outer teeth. Interaction forces omit the applied motor and load. Continuing the dynamics requires the original machinery for rotor constraints, feedback and damping.

```python
from ase import units
from atompile.ase import iter_bevel_motion

db = open_study("bevel-launch")
for atoms in iter_bevel_motion(db, "p59-refined-forward"):
    v_angstrom_ps = atoms.get_velocities() * (1000 * units.fs)
    end = atoms.arrays["motor"]
    print(atoms.info["time_ps"], v_angstrom_ps[end][0], atoms.get_forces()[end].sum(axis=0))
```

[Bevel Restart](bevel-launch.md#what-happened-after-the-switch) has eight runs. Reading a run without `member` gives the forces used by the integrator. On a neural run, select an individual member to inspect predictions at the positions followed by the ensemble mean. The predictions include extrapolation failures. The ASE reader reproduced all 1,208 stored force fields and 2,416 individual model predictions.

```python
import numpy as np
from atompile.ase import iter_bevel_motion

db = open_study("bevel-restart")
run = "p59-refined-reverse-ensemble-50as"
peak = max(iter_bevel_motion(db, run, member=2),
           key=lambda atoms: abs(atoms.get_charges()).max())
q = peak.get_charges()
i = int(np.argmax(abs(q)))
print(peak.info["step"], i, peak[i].symbol, q[i], q.sum())
```

Step 199 gives **+21.477 e on carbon 8811** while the sum over 10,092 sites is about +0.00000152 e. Check individual site values before using a nearly neutral total as evidence of a reasonable prediction.

### Recover the order of a reserved trajectory

The [MD22 work check](training.md#check-the-recorded-work) uses the source frame numbers for the two reserved systems. These numbers differ from the order of records in the physical tables. Use `frame` in `md22_sequence` to sort. Then join to coordinates on `(lock_id, frame_row)`. The carbon edition includes a copy of this map.

```python
from pathlib import Path
import pyarrow.parquet as pq

root = Path("artifacts/snapshots/v1/carbon")
order = pq.read_table(root / "provenance/md22_sequence.parquet")
tube = order.filter(order["source"].to_numpy() == "md22-tube").sort_by("frame")
frames = pq.read_table(root / "data/carbon_forces/audit", filters=[("source", "=", "md22-tube")])
positions = {(x["lock_id"], x["frame_row"]): i for i, x in
             enumerate(frames.select(["lock_id", "frame_row"]).to_pylist())}
keys = tube.select(["lock_id", "frame_row"]).to_pylist()
ordered = frames.take([positions[k["lock_id"], k["frame_row"]] for k in keys])
assert ordered["geometry_sha256"].equals(tube["geometry_sha256"])
print(tube["delta_energy_ev"][0], tube["estimated_delta_ev"][0])
```

For the full snapshot, the time map is `data/md22_sequence/audit/md22_sequence.parquet`. The source row in each original file also indexes that file’s normalized frames. The last frame has no next-frame quantities. Use `md22_direction` to inspect predictions on single atoms. Neither source is part of a training split.

### Train from conversation pairs

[AtomPile SFT](../cards/sft.md) is the smallest edition for straightforward language-model training. Each record has a one-message user `prompt` and a one-message assistant `completion`. Train on the completion tokens. Filter and weight records using the separate task, source and group columns. These are simulation or reference answers. The edition does not contain the self-play trajectories.

```sh
base=artifacts/snapshots/v1
atompile sft "$base/atompile" "$base/sft" --report reports/sft.json
python scripts/check_release.py "$base/sft"
```

The builder accepts `--sha256` for the parent’s manifest. Choose one or more configurations with `--families` to make a smaller edition. The builder checks the original sharded input, the training split, unique prompt IDs and the answer menus. It also checks the readback of each output shard. All six configurations use the same two-message convention.

| Configuration | Target | Source of supervision |
| --- | --- | --- |
| `machines` | One placement code or five space-separated program codes | Nominal choices and the search teacher |
| `science` | One option letter | The nine tasks from `tasks_aligned` |
| `local_forces` | One of six directions | Signed components in a neighbor-defined frame |
| `revisions` | One available placement after earlier calls | Best remaining simulated robust utility |
| `library` | Five codes from a menu of 16 programs | Best robust utility at fixed speed |
| `powered` | Five codes from the same menu | Best robust utility with steady torque and a spring-mounted output |

The assembly cache has a placeholder answer used for tokenization. The [conversation builder](../src/atompile/sft.py) reads the five actual teacher choices from the measured program and verifies them against both the cached input and the published menu. The assembly prompt also gives a code-to-cut legend reconstructed from both rotor graphs. In `machines`, `id` preserves the original prompt hash for the join. The two whole-program configurations share the parent request. They append the motor condition and complete menu and use `nanollm.gears.tournament.fingerprint([family, request_id])` for distinct IDs. The builder rechecks the winner against all 16 measured scores. Treat these alternative motor conditions and the original assembly question as a group. Programs retain leading zeros, including uncut choices `000` and `100`.

```python
from datasets import load_dataset

data = load_dataset("artifacts/snapshots/v1/sft", name="machines", split="train", streaming=True)
for row in data.shuffle(seed=7, buffer_size=8192).take(3):
    print(row["task"], row["prompt"][0]["content"])
    print(row["completion"][0]["content"])
```

The [conversational format](https://huggingface.co/docs/trl/en/dataset_formats) is suitable for [completion-only training](https://huggingface.co/docs/trl/en/sft_trainer). Inspect token lengths under the target tokenizer. A truncated question can lose the cut legend or the answer. Set a sampling policy deliberately. Chemistry greatly outnumbers the design requests. The local and file-axis presentations of a force can share a site, and a revision can repeat the original request. Reserve the parent’s validation and test partitions. Use the [original training files](training.md#data-boundaries) for exact replication of the published experiments.

#### Balance design and science in a training file

One pass over the full edition has many more atom-identification questions than mechanical requests. For a smaller run with more even coverage, sample **up to a fixed number per task in each configuration**. Use a new output folder and the SFT edition as input. This optional recipe is for future training. The [seven fitted adapters](training.md#how-much-training-ran-on-the-spark) used their own curricula.

```sh
atompile mix artifacts/snapshots/v1/sft artifacts/examples/mix --per-task 2048 --seed 1900
```

Within each task, the [sampler](../src/atompile/mix.py) takes one row from each source per round until the cap or exhaustion. It uses a seeded hash for source order, a separate ranking within a source and a third ranking to shuffle the output. Rows are drawn without replacement. Repacking the input shards leaves both the selections and their order unchanged. A larger cap with the same seed contains the smaller sample. Changing seeds can reuse examples. The sample overrepresents small sources relative to the full corpus.

The assembly task with separate choices for each field and both 16-program variants get the **same set of operating requests**. Each version retains its own instructions and answer. All three records share an `assembly_key` derived from the request before specifying the drive and menu. Other rows have a null key. The group, task, source, original ID and `family` fields are metadata. Only the user message is input to the predictor. Keep evaluation on the [separate held-out questions](#score-a-new-model).

```python
from datasets import load_dataset

mixed = load_dataset("json", data_files={"train": "artifacts/examples/mix/train.jsonl"},
                     split="train", streaming=True)
for row in mixed.take(3):
    print(row["family"], row["task"], row["completion"][0]["content"])
```

`selection.json` records the number of available and selected rows per source, parent hashes, settings and the SHA-256 of `train.jsonl`. Use that last digest as `MIX_SHA` with the installed tokenizers to measure the input and answer budget. A fixed number of rows per task gives longer answers more loss tokens.

```sh
python scripts/count_sft.py artifacts/examples/mix --mix --sha256 "$MIX_SHA" \
    --report reports/mix-lengths.json
```

The [v1 sample](../reports/sft-mix.json) contains **34,816 examples** from 17 tasks. For 1,600 of the 2,048 matched assembly requests, changing the motor changed the teacher's answer. Both computers wrote the same JSON Lines file. The [token counts](../reports/mix-lengths.json) give 14,403,514 tokens for GPT-OSS and 12,652,912 for Inkling, of which 118,784 are completion tokens with either tokenizer. The longest examples have 1,203 and 1,191 tokens respectively. This is an example curriculum built after the original training run.

#### Check the loss mask

The included [encoder](../src/nanollm/posttrain/supervised.py) needs the corresponding pinned `tokenizer.json` in `.local/checkpoints/<model>/<revision>/`. It verifies the hash and uses the same [direct answer prefix](../src/nanollm/posttrain/text.py) as the original comparison. It accepts one assistant answer including a multi-code program. The causal language-model labels are unshifted. The model shifts them for next-token loss. The prefix has label −100, so only the completion and its final stop token contribute. The encoder rejects examples that would need truncation.

```python
from datasets import load_dataset
from nanollm.posttrain.supervised import CompletionEncoder

rows = load_dataset("artifacts/snapshots/v1/sft", name="machines", split="train", streaming=True)
encode = CompletionEncoder("gpt-oss", max_length=4096)
training = rows.map(encode, batched=True, batch_size=64, remove_columns=rows.column_names)
example = next(iter(training))
labels = [x for x in example["labels"] if x != -100]
assert labels == example["input_ids"][-len(labels):]
print(encode.codec.tokenizer.decode(labels, skip_special_tokens=False))
```

For the other tokenizer, pass `"inkling"`. Pad input IDs and attention masks for batching, padding the labels with −100. Inspect the exact context budget before fitting.

```sh
python scripts/count_sft.py artifacts/snapshots/v1/sft --sha256 "$SFT_SHA" \
    --report reports/sft-lengths.json
```

Here `SFT_SHA` is the digest of the **training edition** manifest. The receipt reports counts by task and configuration, including the answer and terminator. This is the cost in tokens of a single pass through the exported prompts under these formats. The original experiments trained on smaller curricula and optimized answer codes directly.

One pass through all six configurations, with no padding or truncation, gave the following [measured token counts](../reports/sft-lengths.json).

| Configuration | Examples | GPT-OSS tokens | Inkling tokens | Scored tokens on either |
| --- | ---: | ---: | ---: | ---: |
| Science | 2,481,800 | 573,059,983 | 425,200,997 | 4,963,600 |
| Machines | 20,920 | 10,327,365 | 9,440,839 | 97,136 |
| Revisions | 19,200 | 7,356,290 | 6,443,105 | 38,400 |
| Local forces | 16,384 | 4,036,541 | 3,044,931 | 32,768 |
| Fixed-speed library | 6,912 | 8,107,734 | 8,017,878 | 69,120 |
| Torque library | 6,912 | 8,308,182 | 8,225,238 | 69,120 |
| **Total** | **2,552,128** | **611,196,095** | **460,372,988** | **5,270,144** |

Most targets are one choice and a stop token. The 20,736 complete programs take ten tokens including the stop. A 1,024-token window would lose both library configurations, 13,824 examples in total. A 2,048-token window fits every example under these formats. The longest records take 1,203 GPT-OSS tokens and 1,191 Inkling tokens. For [the actual optimizer workload](training.md#how-much-training-ran-on-the-spark), count repeated exposures to the selected examples separately.

### Train on self-play comparisons

[AtomPile Preferences](../cards/preferences.md) is a separate edition for [pairwise training](https://huggingface.co/docs/trl/en/dataset_formats#preference). Each pair names the same request, a higher-scoring five-code design and the opponent it beat. Preserve the comparison even if the historical rival won. Remove ties. Each side carries its own pass count across the measured conditions, two for powered and three for the other leagues. Both designs can fail. This edition covers the three language-model design leagues whose actual contests were recorded. The placement, force and revision policies have training statistics and reward tables without an equivalent per-duel log.

```sh
atompile preferences artifacts/snapshots/v1/atompile artifacts/snapshots/v1/preferences \
    --sha256 "$PARENT_SHA" --report reports/preferences.json
python scripts/check_release.py artifacts/snapshots/v1/preferences --sha256 "$PREF_SHA"
python scripts/count_sft.py artifacts/snapshots/v1/preferences --preferences \
    --sha256 "$PREF_SHA" --report reports/preference-lengths.json
```

Use the parent digest for `PARENT_SHA` and the printed preference digest for `PREF_SHA`. To export just one study, pass `--families assembly`, `--families library` or `--families powered` to the first command. The [builder](../src/atompile/preferences.py) reads the play tables only, plus the rotor legend and notice. It requires one measurement for each candidate and stress, checks the disturbances on both sides, recomputes robust utility and verifies each payoff. `request_id` joins to the original requests. `pair_id` identifies repeated comparisons within a league independently of who won.

```python
from datasets import load_dataset
from nanollm.posttrain.supervised import PreferenceEncoder

rows = load_dataset("artifacts/snapshots/v1/preferences", name="assembly", split="train", streaming=True)
encode = PreferenceEncoder("gpt-oss", max_length=2048)
tokens = rows.map(encode, batched=True, batch_size=64, remove_columns=rows.column_names)
sample = next(iter(tokens))
for side in ("chosen_ids", "rejected_ids"):
    print(encode.codec.tokenizer.decode(sample[side], skip_special_tokens=False))
    sequence = sample["prompt_ids"] + sample[side]
```

The tokenizer checks that both full sequences have the same prompt prefix and different completions. Both suffixes include the final stop token. When comparing log probabilities, sum only the suffix log probabilities conditioned on the common prefix. The length audit counts two sequences per pair. A standard conversational trainer can use the raw `prompt`, `chosen` and `rejected` columns with its own chat template. Check formatting and context limits before mixing these methods.

The assembly league recorded 12,288 duels on 768 requests. Two tied. Of 12,286 training pairs, 5,457 winners passed all three trials and in 6,829 pairs both designs missed at least one trial. The learner won 6,203 of the strict comparisons. These are short, rigid-contact tests. A pairwise preference does not certify the design for a complete rotation. Use the parent’s separate evaluation windows and avoid splitting repeated requests across training and evaluation.

The [v1 preference check](../reports/preference-lengths.json) encoded both sides of all 118,171 comparisons. With GPT-OSS those 236,342 sequences contain 275,510,108 tokens. With Inkling they contain 272,441,464 tokens. Both methods counted 2,363,420 completion tokens. Each sequence fits in 2,048 tokens. The [exposure audit](../reports/training-editions.json) also identifies repeat encounters and programs that won with only one drive mode.

#### Repeated encounters and different winners

The league can play the same two programs many times. Keeping each row gives the league's actual sampling frequencies. For a comparison with equal weight per request and equal weight per encountered pair within each request, use the [frequency reader](../src/atompile/exposure.py). It scans only the request and pair identifiers. The sum of all encounter weights on one request is one.

```python
from atompile.exposure import preference_weights
from datasets import load_dataset

folder = "artifacts/snapshots/v1/preferences"
weights = preference_weights(folder, "powered")
rows = load_dataset(folder, name="powered", split="train", streaming=True)
for batch in rows.iter(batch_size=64):
    ids = zip(batch["request_id"], batch["pair_id"], strict=True)
    batch_weights = [weights[key] for key in ids]
    break
```

To use these weights in a loss, multiply each example loss by its weight and normalize by the sum of weights. Sample both contestants from the same row. Keep different motor types separate. Contradictions inside a league, different winners between leagues and a large number of encounters between the same contestants have different meanings.

```sh
python -m atompile.exposure artifacts/snapshots/v1/sft artifacts/snapshots/v1/preferences \
    --report reports/training-editions.json
```

The audit verifies that both editions have the same parent. It checks equality of the actual user message bytes, associates the three assembly curricula before the program lists were added and compares winners for each distinct pair present in both whole-program leagues. That last subset may differ from all possible comparisons. The two leagues change the drive, support, duration and disturbance panel together. A changed winner does not identify a single cause.

The 118,171 strict preferences include repeated matches. None of the three leagues changes the winner of a repeated pair on a given request. A single comparison can occur up to 55 times. A request with only ties supplies no preference row.

| League | Rows | Distinct request and program pairs | Requests with at least one strict pair |
| --- | ---: | ---: | ---: |
| Separate edits and placement | 12,286 | 12,286 | 768 |
| Complete program, prescribed speed | 54,840 | 17,328 | 764 |
| Complete program, steady torque | 51,045 | 14,084 | 749 |

On the 6,912 supervised requests shared by both program libraries, the motor tests changed the teacher's top program **5,445 times**. During self-play the libraries sampled 6,196 of the same unordered program pairs on the same requests. Their preferred designs differed in **2,381** comparisons. Keep the sentence that identifies the drive in the training input.

#### Two programs that exchange places

On 337 shared comparisons, each motor's winner passed every trial on its panel and its opponent missed at least one. In **67** of those comparisons across **43** requests, the winner changed. The audit records the first matching row in each league under `motor_switches.pairs`. Each entry includes `request_id`, `library_row` and `powered_row`. Rows are zero-based and follow [the reader's order](#read-a-few-rows-before-copying-everything).

The first example in powered row order asks for S8–S8 at a center distance of 59.95 Å, 36 ps per tooth and −1,350 pN nm. The support limit is 10 nN. The objective prioritizes low reaction. Both learners saw the same intact-center measurement and the same menu. Here are the pass counts from the two short training panels.

| Design | Prescribed speed | Steady torque |
| --- | ---: | ---: |
| `057 154 200 305 407` | **3 of 3** | 1 of 2 |
| `003 103 200 303 402` | 0 of 3 | **2 of 2** |

```sh
D=artifacts/snapshots/v1/preferences
atompile inspect "$D" library train --offset 15792 --take 1 --columns request_id chosen rejected chosen_passes rejected_passes challenges
atompile inspect "$D" powered train --offset 389 --take 1 --columns request_id chosen rejected chosen_passes rejected_passes challenges
```

Add `prompt` to each list of columns to compare the two instructions. These are training rows. Keep both versions together when sampling, including any repeats. The [held-out motor evaluation](library.md#full-cycles-under-steady-torque) uses separate windows and longer runs.

### Score a new model

Start with the **validation** split. The [exam builder](../src/atompile/exam.py) reads verified tables in a local AtomPile snapshot. It reconstructs every placement payoff in a temporary directory and checks each of the 16 whole programs against four recorded trials. The scorer works without a GPU or a running simulator.

```sh
atompile exam artifacts/snapshots/v1/atompile artifacts/practice
```

Keep the parent snapshot, `key.jsonl`, archived responses and scores away from the model. Send just `prompts.jsonl` to the inference process. Each line has a user message in `prompt`, an explicit menu in `choices`, and the `section`, `task` and `id` for routing. The ID is the SHA-256 of the UTF-8 message text. This example always picks the first option. Replace that line with one response from your model.

```python
import json

with open("artifacts/practice/prompts.jsonl", encoding="utf-8") as lines, open(
    "artifacts/responses.jsonl", "x", encoding="utf-8"
) as responses:
    for line in lines:
        q = json.loads(line)
        answer = q["choices"][0]
        print(json.dumps({"id": q["id"], "answer": answer}), file=responses)
```

```sh
atompile score artifacts/practice artifacts/responses.jsonl --report artifacts/score.json
```

The [same scorer](../src/atompile/grade.py) runs with just Python 3.11 or later. Replace `atompile score` with `python3 src/atompile/grade.py`. It checks every exam file against `exam.json`. Use `--sha256` with the printed exam digest to pin the key independently. Keep the source catalog, CAD license and force reference with the exam.

Return every ID exactly once, in any order. Use a string, including any leading zeros and spaces between codes. Surrounding whitespace is stripped. Use JSON `null` to abstain. Invalid answers and abstentions count as incorrect, receive zero passes or work and get −1 for utility or alignment. Additional, repeated and missing IDs stop the evaluation. State whether you restricted generation to legal choices.

| Section | Validation | Test | Score |
| --- | ---: | ---: | --- |
| `science` | 1,652 | 2,502 | Mean accuracy over eight task types, with ANI-2x corrections |
| `local_forces` | 1,536 | 2,048 | Six-way accuracy, mean alignment and fraction with positive force projection |
| `placement` | 1,232 | 2,432 | Mean robust utility with equal weight per machine, plus pass counts |
| `library` | 72 | 128 | Fixed-speed trials and mean fraction of supplied work delivered, with failures at zero |
| `powered` | 72 | 128 | Steady-torque trials and capped fraction of target work, with failures at zero |

Use `--sections library powered` on the exam command to practice only complete gear designs. Both sections present the same menu and observation for each request. Their motor instructions differ. `paired` also scores each answer on the other drive. Read familiar and reversed orders separately. Compare work only within one drive. Validation measures shorter runs. The test uses complete cycles.

For placement, `all_pass` counts requests passing all four bearing, 27 static or 36 moving conditions. `solvable` counts requests with any such answer. The [placement and science composite](training.md#held-out-placement-results) rescales each placement utility with `(1 + utility) / 2`, then weights bearings 30%, static gears 25%, moving gears 25% and science 20%. The local direction and whole-program exams stay separate.

Use `--split test` only after freezing your selection. The original adapters used separate structured menus. Rescoring their decisions on the longer program prompts checks the evaluation tables. To measure generation from the new messages, run fresh inference on those messages.

#### Check the recorded predictions

The [v1 measurement](../reports/exam.json) includes **4,564 validation and 7,238 test prompts**. All 11,802 were absent from the 2,552,128 supervised rows and the 118,171 preference pairs, including a check of the shorter program briefs before appending menus. Replaying the selected checkpoints gave a placement and science score of 0.480018 on the aligned labels. The original test used three different ANI force answers.

The example below scores the selected responses on a local build. Only the grading script, test folder, responses and standard Python library are needed. Use the new key digest if you make a different exam.

```sh
python3 -I -S src/atompile/grade.py artifacts/examples/exam/test \
    artifacts/examples/exam/selected.jsonl \
    --sha256 719884e271e08e6c01ec55691527e5b2dc781ac9a190e7bf3d4e097ff9ffe671
```

To rebuild the two exam folders and responses from the archived predictions and parent data, use `python scripts/check_exam.py artifacts/snapshots/v1/atompile artifacts/new-exam --sha256 20b84e9d89e715a40861e1a9ba3f82c594bc3515b16da71b01a2a65a1e2d6122 --training reports/training-editions.json --report artifacts/new-exam.json`. This also checks all three sets of responses against the study reports.

Placement utilities are stored to twelve decimal places in the exam key. Conversion stops if it would merge unequal values. The original measurement tables retain full precision. The Linux and macOS builds produced byte-identical validation and test files, with identical scores for the selected submissions.

### Build AtomPile Machines

The [portable edition](../cards/machines.md) collects the geometry, programs and simulation data needed for a first mechanical design experiment. It keeps 88 edited rotors and the original reference parts, the nanotube assemblies, static and moving gear measurements, the complete portable drive environment and the contact diagnostics. It omits the large fields, general chemistry and most training histories. Each retained file is copied and hashed independently. Changes to one snapshot cannot write through a shared Parquet file to the other.

```sh
base=artifacts/snapshots/v1
atompile machines "$base/atompile" "$base/machines" --report reports/machines.json
python scripts/check_release.py "$base/machines"
```

Use `--sha256` on the first command with the *parent* manifest digest. The second command accepts a digest of the *new* manifest. The receipt preserves both. The builder checks every ID, label, split and ordered menu against the original question files before committing the directory.

The default `machine_prompts` configuration gives one schema for all four tasks. The first three ask for a single code. Each assembly example asks for five codes. In the original assembly cache format the nominal `answer` column is a placeholder for the tokenizer. Here the actual joint target comes from the measured teacher competition and is checked against the internal program. Keep the separate output distributions in the model or render all five codes in order for a generative sequence model.

```python
from datasets import load_dataset

data = load_dataset("artifacts/snapshots/v1/machines", name="machine_prompts", streaming=True)
for row in data["train"].take(5):
    print(row["task"], row["prompt"], " ".join(row["target"]))
    assert all(t in allowed for t, allowed in zip(row["target"], row["legal_codes"], strict=True))
for split in ("play", "validation", "test"):
    assert all(row["target"] is None for row in data[split])
```

Only train rows have targets in this view. The lower-level `design` configuration retains the original nominal answers on all splits for reproducing the research. Self-play and clean evaluation require that a policy see only its prompt, legal codes and permitted simulator observations. Keep retrospective tables and reference answers out of context. To recover the simulator files, use `atompile workspace` with `--tasks gear bearing drive assembly` and omit `--fields`.

### How many machine requests have a solution?

The [coverage audit](../reports/machine-coverage.json) checks all 38,528 requests in `machine_prompts`. A placement choice is one code. A complete assembly requires five codes. In each case a request describes the job. Many requests can use the same parts and some can select exactly the same installation.

| Task | Training | Self-play | Validation | Test | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit a bearing | 2,208 | 2,208 | 336 | 512 | 5,264 |
| Static gear placement | 7,000 | 6,000 | 512 | 960 | 14,472 |
| Drive moving gears | 4,800 | 4,800 | 384 | 960 | 10,944 |
| Choose cuts and mounts | 6,912 | 768 | 72 | 96 | 7,848 |
| **Total** | **20,920** | **13,776** | **1,304** | **2,528** | **38,528** |

**We can exhaust the placement menu.** For each of 30,680 requests, check every allowed code at every condition. Require the same choice to pass all conditions. These counts cover 2,286,600 request and action combinations, scored 60,376,200 times using the measured tables. One motion can enter more than one score. The last column asks how often the nominal optimization rule alone picks a choice that passes everything. It can be applied offline on all splits, even when the training target is withheld.

| Task | Conditions per choice | Requests | Solvable at nominal | Solvable across all | Nominal winner passes all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bearing | 4 | 5,264 | 5,264 | 5,242 | 4,341 |
| Static gears | 27 | 14,472 | 13,558 | 9,894 | 4,986 |
| Moving gears | 36 | 10,944 | 10,006 | 3,114 | 1,232 |

On the moving gears, only **38,666 of 820,800 choices** meet all 36 conditions. For 496 requests exactly one does. Of the 960 test requests, 927 have some nominal solution, 241 have a solution that passes everything, and all 241 use H16–S16. Short tests use two pitches. The [full-cycle evaluation](motion.md#what-survived-a-full-cycle) includes later engagements and different disturbances. The [robust placement supplement](robust.md) gives alternative answers for training, plus paired examples of failures under stress.

**Assembly coverage depends on what was tried.** In the 6,912 training requests the search teacher tried 32 nominal assemblies apiece and found a pass on 6,786. In self-play, 601 of 768 requests had at least one program pass all three challenges in its match. On the original 96 test requests, at least one of seven methods passed all four full-cycle conditions for 32 requests. The seven methods sometimes chose identical programs. Their 672 proposals represented 487 distinct choices when counted within requests.

**The 16-program test used its own 128 requests.** These are distinct from the original 96. With all 16 programs evaluated on each request, 64 had an all-condition solution under prescribed speed and 73 under steady torque. Those programs come from a restricted library. This says how often a solution exists in that menu. It does not give the pass rate of any model.

To reproduce the audit, use `python scripts/machine_coverage.py artifacts/snapshots/v1 --out artifacts/machine-coverage.json`. This also checks every field of the portable drive feedback against the original motion tables.

## Get coordinates and labels from a local snapshot

The [geometry index](../src/atompile/index.py) contains a pointer for every retained physical frame. The [measured index](../reports/geometry-index.json) has 35,226,727 distinct coordinate keys for 36,028,913 rows. It identified 644,223 additional copies within individual sources and 157,963 across sources. A total of 157,849 keys occur in more than one source. Many are deliberate measurements by different methods. All 11,502 unique audit keys were absent from the ordinary pool.

| Composition assignment | Rows | Distinct coordinate keys |
| --- | ---: | ---: |
| Train | 29,947,057 | 29,270,154 |
| Validation | 2,963,339 | 2,897,388 |
| Test | 3,106,572 | 3,047,683 |
| Separate audit | 11,945 | 11,502 |

Here are three sample queries on a complete local snapshot with this index.

```sh
pile=artifacts/snapshots/v1/atompile
atompile extract "$pile" artifacts/carbon --composition C --require energy forces --limit 8 --xyz
atompile extract "$pile" artifacts/sic --composition SiC --limit 8 --seed 17
atompile extract "$pile" artifacts/tube --split audit --source md22-tube --limit 1
```

Each directory contains the original normalized rows in `frames.parquet` plus the query, sample IDs, file hashes and manifest digest in `selection.json`. Add `--xyz` for individual extended XYZ files with lattice vectors and periodicity. The Parquet file retains the method, forces, energies and other labels. Use `--sha256` to pin a snapshot digest. All index pieces examined, each parent Parquet file used and the coordinates and label flags of every selected row are checked before the output becomes visible.

The default split is `train`. Select `validation` or `test` to follow the same reduced-composition rule as the science tasks. For example, `C2H6` and `CH3` select the same 1 to 3 ratio of carbon to hydrogen. Counts and ordering distinguish those molecules in the geometry key. Use `--split audit` for the dedicated evaluation sources. Even when their coordinates occur in a pool source, those exact matches are excluded from the three ordinary splits by the extraction command.

By default the command returns the first distinct geometries matching the filters. `--seed` takes a reproducible sample by ranking all matching geometry digests and retaining the lowest seeded priorities. This requires a full index scan. When several methods share a geometry, the first qualifying calculation is used. Supply `--keep-repeats` to sample calculations individually. Use `--geometry` with a geometry digest and `--keep-repeats` to compare all available matches up to the requested limit. The command returns no result when its filters do not match, including a composition assigned to another split.

The SHA-256 input begins with the ASCII bytes `atompile/cartesian-f32-v1` and a zero byte. Append the atom count as a little-endian 32-bit unsigned integer and one byte for the periodic mask with weights 1, 2 and 4. Append one byte per atomic number in site order, then the 3 × 3 cell and N × 3 coordinates in row order, all as little-endian float32 Å. Normalize signed zero first. This detects exact repeats at the resolution delivered. Translation, rotation, wrapping and reordering can all change the key. Energy, charge state, method and measurement arrays do not enter it. Use separate methods and electronic states when comparing targets. Two records with one geometry key can intentionally describe different measurements on the same positions.

### Export a labeled sample for ASE

For a small cross-section, take up to four distinct structures from **each contributing source in each split**. These commands use the full snapshot. Keep the audit sample separate.

```sh
pile=artifacts/snapshots/v1/atompile
out=artifacts/examples/frames
for split in train validation test audit
do
    atompile extract "$pile" "$out/$split" --per-source 4 --seed 1900 --split "$split" --extxyz
done
python scripts/check_extxyz.py "$out/train" "$out/validation" "$out/test" "$out/audit"
```

The [extended XYZ format](https://docs.ase-lib.org/ase/io/formatoptions.html#extxyz) lets other programs read positions, cells, periodic axes and available single-point labels from one text file. Only the check and the following Python example need ASE. Missing quantities stay absent. The coordinates and cells use Å, energies use eV and forces use eV/Å.

```python
from ase.io import iread

for atoms in iread("artifacts/examples/frames/train/frames.extxyz", index=":"):
    labels = atoms.calc.results if atoms.calc is not None else {}
    print(atoms.info["source"], atoms.info.get("method"), len(atoms), list(labels))
```

Keep `CREDITS.txt` and `selection.json` with the sample. The zero-based `selection_index` links each structure to the full Parquet row and parent file address. `--extxyz` always uses [the independent ANI-2x reference](#independent-alignment-with-the-authors-archive) for both the Parquet and text outputs. It rejects raw force diagnostics. Use the Parquet file for stress and charges. Check chemical system, method and energy reference before pooling labels.

`--per-source` replaces the default total limit of eight. A geometry shared by two sources can appear once in each. Use `--require energy forces` for fully labeled examples, or `--keep-repeats` to keep separate calculations on one structure. The combined limit is 10,000 per extraction. A source can have fewer matching structures, or none, in a given split. Moore's CAD parts are available separately in [the source browser](#browse-the-sources-offline).

The [ASE readback](../reports/extxyz.json) covers all 60 physical sources. Across four splits it recovered 550 records, 540 distinct geometries, 26,587 atoms, 501 energies and 24,282 force vectors. It checked 303 non-diagonal cells as well as 12 frames with independently sourced ANI-2x forces.

### Browse the sources offline

Use the structure atlas when deciding which collections to extract. Each page contains actual coordinates from the chosen snapshot. The first command is suitable for exploring pool examples without opening the validation, test or audit frames. The second is a diagnostic view for use after selection. Keep both outside the snapshot.

```sh
atompile atlas artifacts/snapshots/v1/atompile artifacts/train.html --split train
atompile atlas artifacts/snapshots/v1/atompile artifacts/inspect.html --split all --include-audit
```

The [builder](../src/atompile/atlas.py) verifies the input index files, selected table hashes and row identities. Supply `--sha256` to pin the manifest. Each collection contributes up to `--per-source 3` structures with at most `--max-atoms 2048` sites. The selector takes the smallest exact geometry hashes and keeps only the first measurement of each geometry in that source. This is a repeatable preview. It is not a representative statistical sample. Sources with no eligible examples in the requested split are absent. For Moore's CAD files it picks the smallest assemblies with no placeholder sites. ANI-2x vectors always come from the independent archive.

Pick a source and frame. Drag the structure to rotate it, tap an atom or enter its one-based number. Use **Center atom** to keep it in view while zooming. The position and force components remain in the original frame. Force arrows use a separate scale per structure. Dashed lines outline a supplied periodic cell. Only the CAD examples draw bonds. The original collection link, version, attribution, object and geometry ID travel with the example.

**Save XYZ** writes an extended XYZ with positions in Å, the lattice, periodicity and any available forces in eV/Å. **Save record** includes the other labels with the selected row, locator, source and manifest. Source row numbers and CAD indices use the stored indexing convention. The rendered pages contain external data and labels. Keep them private pending the same source review as the full snapshot.

### Stream structures for training

The [batch reader](../src/atompile/stream.py) walks the index and reads only physical files contributing to the selection. Each PyArrow record batch has at most `batch_size` rows. Rows retain the source and method, cell, periodic axes, coordinates, available labels and exact geometry key. This example uses the original ANI-2x archive automatically.

```python
from atompile.stream import frame_batches

root = "artifacts/snapshots/v1/atompile"
batches = frame_batches(
    root, split="train", source="ani2x",
    required=("energy", "forces"), distinct="source", batch_size=512,
)
batch = next(batches)
print(batch["force_origin"][0], batch["geometry_sha256"][0])
print(batch["n_atoms"][0], batch["max_force_ev_a"][0])
batches.close()
```

Omit `source` to read across sources. Compare energies within a matched method and chemical system. `split` applies the same composition grouping as the language tasks. Train, validation and test all exclude exact matches to audit geometries. Use `split="audit"` separately. The default preserves duplicate calculations. `distinct="source"` keeps the first occurrence per source. `distinct="global"` keeps the first across all sources. These representatives are fixed before filtering by label or source. The first copy of a structure can lack a label that another copy has.

To divide the stream between readers, pass the same `workers` count and a different `worker` index from zero for each reader. Each object belongs to one worker, so counts may differ. Rows arrive in source order. Shuffle within the chosen split when training. The reader verifies the digest of each open shard. Supply `sha256` with the manifest digest to pin the whole selection. Where ANI-2x occurs, it requires the `ani_reference` table, checks atom and row alignment, substitutes the referenced forces and recomputes the maximum norm. The `force_discrepancy` field preserves the result of comparing against the original input.

For a full pass that also recomputes every coordinate key and composition group, run `python scripts/check_stream.py artifacts/snapshots/v1/atompile --report reports/frame-stream.json`. To limit the check use `--source ani2x --splits train` with a separate report.

The [full v1 check](../reports/frame-stream.json) took 9 minutes 33 seconds on the Spark. It recomputed the group and coordinate key for every row, checked force provenance and reproduced the following totals. Each column includes repeated calculations unless labeled distinct.

| Split | Frames | Distinct geometries | Atom sites | Frames with forces |
| --- | ---: | ---: | ---: | ---: |
| Train | 29,947,057 | 29,270,154 | 1,014,365,774 | 24,771,736 |
| Validation | 2,963,339 | 2,897,388 | 101,726,643 | 2,428,395 |
| Test | 3,106,572 | 3,047,683 | 98,852,883 | 2,594,220 |
| Audit | 11,945 | 11,502 | 2,794,132 | 11,134 |
| **All** | **36,028,913** | **35,226,727** | **1,217,739,432** | **29,805,485** |

## Verify force labels before fitting

**Exclude raw `ani2x` force targets from new experiments.** This warning applies to our pinned [ColabFit Parquet copy](https://colabfit.org/id/DS_rde4chkdmm18_0). It also applies to force questions generated from those rows. Preserve their source values to reproduce the frozen experiments. Coordinates and total energy alone did not detect this problem.

`atompile extract --require forces` skips that source before selecting one record per geometry. Use `--allow-suspect-forces` to inspect the original measurements. Geometry or energy queries can still return these rows. See the zero-based `suspect_force_rows` in `selection.json`. The local-force study excludes the entire source, including examples that agree with another calculation.

To reproduce the diagnostics, run these commands on a complete v1 selection after creating the inventory and geometry index. Include `--overlap artifacts/atompile/overlap --quality artifacts/atompile/quality` when packaging with the index.

```sh
python scripts/compare_sources.py
python scripts/audit_forces.py
```

The [source comparison](../reports/source-comparisons.json) pairs the first observation per source for each shared geometry. Of 158,077 pairs, 157,558 had forces on both sides. The test of signed direction considers sites where both magnitudes lie strictly between 0.05 and 30 eV/Å and each second-largest absolute component is at most 93% of the largest. For 78,263 matched MAD PBE and r²SCAN geometries the agreement was 84.08% on eligible sites. Different methods can give different answers. For 75,534 matched ANI-1x and ANI-2x geometries, all stored energies agreed exactly but the direction agreement was only 66.41%.

The [force diagnostics](../reports/force-diagnostics.json) checked atomic numbers, positions, configuration IDs, energies and forces directly against **all 1,635,852 retained rows** from the 94 locked ANI objects. Stored values matched after conversion to the published precision. For the 75,534 paired geometries, minimum total squared force distance gave a match within 0.0001 eV/Å on every vector. Of these, **47,769 needed a permutation**. All 563,979 moved vectors stayed within element. ANI-1x had lower residual torque in every such case. Inferring a permutation from the targets is a diagnostic only. It cannot independently identify the true force on an atom.

For 11,440,446 nonperiodic frames with force labels we measured the net force and the magnitude of the sum of (position minus centroid) cross force. We flagged torque above 0.05 eV when the ratio to the Frobenius norm of the forces was also above 0.1 Å. There were 498,676 flags among 1,556,776 ANI-2x frames, zero among 79,076 ANI-1x frames and 1,934 among 9,684,709 OMol25 frames. Finite precision, numerical quadrature and external fields or constraints can affect the residual. Small torque does not prove correct order. Periodic calculations are excluded from this measure.

### Independent alignment with the authors’ archive

The [original ANI-2x release](https://zenodo.org/records/10108942) supplies a check independent of ANI-1x. We used the ωB97X/6-31G(d) file with 9,651,712 structures. The 3,705,675,413-byte archive is additional reference material outside the 2,404-object inventory. It has a [separate receipt](../reports/ani-reference.json), DOI 10.5281/zenodo.10108942 and CC BY 4.0 license. Credit Huddleston, Zubatyuk, Smith, Roitberg, Isayev, Pickering, Devereux and Barros (2023). Use their energy in Hartree and force in Hartree/Å. Multiply both by the Hartree-to-eV factor.

1. Match each source name to one zero-based structure within an atom-count group. Reject missing, conflicting or repeated matches. Check energies to 10⁻⁷ relative tolerance.
2. For each stored site require a unique author site of the same element at the same position within 10⁻⁵ Å. Require a bijection. Use only this map to assign the author's vector. Across 24,226,080 sites in 1,556,776 structures the largest position discrepancy was zero.
3. Compare each assigned vector to the one stored at that site. In 498,857 structures the largest difference exceeded 10⁻⁴ eV/Å. For every one, torque was lower with the author vectors. The torque rule detected 498,674 of them and flagged two others. Four author structures still exceeded the torque thresholds.
4. As a [check on the mechanism](../reports/ani-order.json), each affected structure’s raw forces agree with the **unpermuted** author sequence even though its coordinates were reordered within the same elements. Applying the coordinate permutation brings all vectors within 7.63 × 10⁻⁶ eV/Å. Minimum-cost matching finds 6,387,778 moved vectors and no cross-element moves. Signed dominant direction changes on 4,524,711 of 21,956,956 sites eligible in both versions. These statements concern the pinned objects and the retained sample.

The new default question configuration in a complete snapshot is `tasks_aligned`. It replaces each such force target in the prompt's own axes, and drops cases outside the original force and ambiguity cutoffs. It preserves IDs, prompts, choices, composition groups and all other targets. Use `tasks` for raw reproduction. Never concatenate them. `ani_force_labels` links their differences by collection, split and ID. The frozen model comparison and continuation keep their original targets and checkpoint decisions. Of 596 affected-source training questions in those runs, 99 answers change and seven no longer qualify. One of six validation answers and three of 53 test answers change. All 59 still qualify. The [label audit](../reports/ani-labels.json) gives counts for each split, including questions excluded after realignment.

[Rescoring the frozen predictions](../reports/force-sensitivity.json) against the corrected test labels moves the selected model from 91 to 90 correct force directions out of 500 and from 0.480068 to 0.480018 overall. Removing all 53 ANI-2x questions gives 81/447 and 0.480048. The ordering of the models is unchanged. These comparisons address evaluation labels only. They do not measure how correcting the training set would change the fitted weights.

To build this layer use the same raw objects and inventory used for the force checks. Install h5py 3.16.0 in the environment used to read the author file. Keep at least 6.6 GB of temporary space in addition to the reserve for extraction. The final label audit requires the validation lock and frozen question sets.

```sh
python scripts/ani_reference.py fetch --reserve-gb 50
python scripts/ani_reference.py locate
python scripts/ani_reference.py match --reserve-gb 50
python scripts/ani_order.py
python scripts/ani_labels.py
python scripts/force_sensitivity.py
```

Include `--ani-reference artifacts/atompile/ani-reference --ani-labels artifacts/atompile/ani-labels` with the task, frozen, index and diagnostic paths in the snapshot build. To retrieve the authors’ vectors from that snapshot, use the following command.

```sh
atompile extract artifacts/snapshots/v1/atompile artifacts/ani-demo --source ani2x --require forces --ani-reference --limit 3 --seed 501 --xyz
```

See `selection.json` for the DOI, original row, permutation and per-frame error. This option keeps all coordinates in the order used by `frames`. The original maximum force is recomputed from the referenced vectors.

## Question pool

Use the **2,955,770** questions from 55 sources in `tasks_aligned` for new training. The [replay](../reports/question-replay.json) checked the answer to every question against its source measurements.

| Question | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Species | 823,572 | 79,698 | 76,739 |
| Force | 584,000 | 54,458 | 49,437 |
| Angle | 220,454 | 20,730 | 18,999 |
| Neighbor shell | 104,129 | 9,451 | 9,041 |
| Energy | 13,846 | 971 | 696 |
| Density | 47,787 | 3,694 | 4,351 |
| Phonon | 5,042 | 470 | 445 |
| Population | 510,428 | 56,413 | 53,192 |
| Vibration | 172,542 | 18,162 | 17,023 |
| **Aligned** | **2,481,800** | **244,047** | **229,923** |

The [original merge](../reports/curriculum.json) retained 2,956,419 prompts, split into 2,482,358 train, 244,095 validation and 229,966 test. It encountered 17,248 repeated input occurrences and rejected 7,686 distinct prompts whose group or labels disagreed. Those counts overlap. Its 120 shards occupy 442,230,701 bytes. The [site alignment](#independent-alignment-with-the-authors-archive) changed 6,729 force answers and removed 649 force questions. Counts for the other eight tasks stayed the same.

Source weights are uneven. ALEX 2D alone contributes 624,120 training questions. The [model experiment](training.md) uses earlier, fixed selections, so the size of the complete question pool should never be read as its training exposure.

### How much of the collection reached the model?

The comparison and the continuation selected 37,201 science questions for training. The local force adapter added 16,384 supervised questions and 4,096 self-play situations. The counts here give each question one vote regardless of the number of epochs, opponent samples, or appearances in a validation report. Mechanical training is counted [separately](training.md#data-boundaries).

| Science inputs for fitting | Sources | Questions | Source rows | Different geometries | Atoms in those geometries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Placement, including the comparison | 50 | 37,201 | 39,597 | 39,560 | 1,549,117 |
| Local force, supervision and play | 42 | 20,480 | 20,480 | 20,468 | 1,258,465 |
| Combined | 51 | 57,681 | 60,077 | 59,989 | 2,805,929 |

An energy comparison can use two frames. Several different questions may refer to one frame. A source row is an address within a particular source file. The geometry check reads the complete ordered species list, coordinates, cell and periodicity flags using the [same precision as the index](../src/atompile/index.py). Translations, rotations and atom permutations can change this identifier. Distinct geometries can be close neighbors along the same dynamical trajectory. The atom totals count atoms in the **underlying frames**. Only a local environment or selected observables may reach the prompt.

The force adapter used disjoint row addresses. It nevertheless reused **39 geometries** from placement, 25 in its training split and 14 in play. Twenty of these involved the carbon layers and Wen collections. Another three matched between force supervision and play. The [paired methods](#comparing-computational-methods) illustrate one reason to keep different labels on a common structure. Both supervision and play are optimization data.

The [per-source accounting](../reports/science-sources.csv) also ships as `provenance/science-sources.csv`. Its 61 rows connect the citation, upstream license identifier, verified bytes and normalized frames to the aligned question counts and the actual model selections. Summing per-source geometry counts can double count data shared by several collections. Use the [global totals](../reports/science-sources.json) in `provenance/science-sources.json`. The `coordinate_aliases` field lists every selected geometry with two or more source addresses, including the question IDs, roles and source rows. Across all three roles, the 65,419 distinct questions reference 68,025 source rows and 67,927 geometries. The `boundaries` field shows zero shared question IDs, reduced compositions, row addresses or exact ordered geometries between any two of fitting, validation and test. The checker recomputes both files without loading the model.

```sh
python scripts/science_sources.py artifacts/snapshots/v1/atompile
```

### Local force pairs and measured steps

The [local force study](training.md#local-force-study) provides three views of each selected example. On a complete snapshot, read `force_frames` for the original geometry, `force_cartesian` for the original prompt and `force_local` for the body-frame question. Use `python scripts/local_questions.py verify --test --output artifacts/snapshots/v1/atompile` to replay the labels from each retained frame. Each table has the same row order within a split, with stable IDs for joins. Only the local prompt is used to train the force adapter. The separate [step study](contacts.md#does-a-small-move-lower-the-energy) has corresponding questions on gear fragments, all candidate moves and actual GFN2-xTB energies. When packaging a full release, include `--direction artifacts/atompile/direction --steps runs/steps` with the contact tables.

## Run a design episode from a snapshot

If you already have the dataset and the installed project, you can recover just the simulator tables and the frozen prompts. The following works in an empty directory with the package installed. It does not require the downloaded archives, a training checkpoint, or a new force-field calculation.

```sh
atompile workspace /path/to/atompile my-study --tasks gear bearing --splits train
cd my-study
python - <<'PY'
from pathlib import Path
from atompile.curriculum import examples
from nanollm.search.env import Episode

brief = next(examples([Path(".local/trial/gear/train.parquet")]))
episode = Episode.from_example(brief, budget=5)
for action in brief.actions[:5]:
    state = episode.step(action)
    print(action, state.best)
PY
```

The command copies the selected files, verifies their lengths and SHA-256 digests and creates a new directory only after validation. Supply `--sha256` with an independently trusted digest of `manifest.json` to pin the release. By default the command includes static gears, moving drives, bearings and both frozen science sets with all splits. The training split includes both supervised and play prompts. Use `--fields` to include the larger grid of raw static contact measurements. The receipt `study.json` records every mapping.

### Recover the assembly training inputs

Add `--tasks assembly` explicitly to restore the exact texts, five-field labels, operating windows and initial measurements used with the 120B model. This uses the archived inputs and original part library. It does not require running the 36,864 teacher simulations. Use the project environment and compile the contact kernels before using the geometry checks.

```sh
atompile workspace /path/to/atompile my-assembly --tasks assembly --splits train validation
cd my-assembly
python - <<'PY'
from pathlib import Path
from nanollm.synthesis import questions, space, teachers

plan = teachers.load(Path("configs/synthesis.json"))
domain = space.Domain()
folder = Path("runs/synthesis/questions")
for role in ("supervision", "play", "validation"):
    rows = questions.read(plan, domain, folder, role)
    print(role, len(rows), "labels", sum(r.program is not None for r in rows))

row = questions.read(plan, domain, folder, "supervision")[0]
print(questions.prompt(row.request, row.reference))
print(space.program_codes(row.program))
PY
```

The archived staging format uses a placeholder in its `answer` column. The supervised target is the five fields printed above. Use `assembly_prompts.target` for ordinary training. The `play` and validation sets have no targets. Only the `prompt` string and legal codes belong in the model input. Test inputs, if requested, go under `runs/original-evaluation` with the original selection receipt. This keeps an old lock out of a new training run. To retrain with this code you still need the starting placement adapter, its training records and the frozen base checkpoint.

## Read a snapshot

```python
from datasets import load_dataset

root = "artifacts/snapshots/v1/atompile"
frames = load_dataset(root, name="frames", split="pool", streaming=True)
example = next(iter(frames))
print(example["source"], example["source_row"], len(example["atomic_numbers"]))
questions = load_dataset(root, name="tasks_aligned", split="train", streaming=True)
question = next(iter(questions))
print(question["prompt"], question["actions"])
```

The generated card lists only configurations and splits with records. See [the card template](../cards/atompile.md) for field meanings. A physical table is grouped by provenance. A task table is grouped by composition or geometry. Keep the task split when reporting predictive performance. Never pass the row's answer, simulator table or hidden condition labels to a policy as input.

## Recover the geometry behind a science question

### Resolve a question by ID or row

Use `atompile question` on the full snapshot or a [four-source build](#build-and-verify). It selects `tasks_aligned` when available, otherwise `tasks`. The split defaults to `train`. A row number is zero-based within that split, in the filename order used by `atompile inspect`. A question ID is stable across the raw and corrected versions if the question survived the correction.

```sh
atompile question artifacts/examples/four-sources/atompile artifacts/my-question --row 0
```

The four-source example starts with a carbon force question. The target in the prompt's axes is approximately (0.417, −1.279, −0.373) eV/Å. The largest component by magnitude points along −y, so the answer is `D`. Check it using the full calculation in [ASE](#use-atompile-with-ase).

```python
import json
from pathlib import Path
from ase.io import read

folder = Path("artifacts/my-question")
answer = json.loads((folder / "answer.json").read_bytes())
meta = answer["details"]
atoms = read(folder / "frames.extxyz")
force = atoms.get_forces()[meta["center"]] @ meta["basis"]
print(force, answer["answer"])
```

For a corrected training example in the **full** snapshot, use its ID. Add `--sha256` and the trusted manifest digest to pin the parent.

```sh
atompile question artifacts/snapshots/v1/atompile artifacts/ani-question \
    --id 000dc6b3851f4eeec6ea15e69a6b6583ba19925cb67da0cc4c134874269cd435
```

Here atom 9 of the 23-site geometry maps to atom 18 of the [authors' calculation](#independent-alignment-with-the-authors-archive), numbering both from zero. The original array would have selected +y. In the corrected array the target is (−0.110, −0.037, −0.516) eV/Å, so `F` denotes −z. The reader refuses ANI-2x examples without both the reference and the corrected question table.

| File | Purpose |
| --- | --- |
| `question.json` | The ID, prompt and legal answers. Send only the prompt and menu to a predictor. |
| `answer.json` | Replayed answer, details, physical observation IDs and optional measurement table name |
| `frames.parquet` and `frames.extxyz` | Full structures in prompt order, including both structures for an energy comparison |
| `density.parquet`, `population.parquet`, `phonons.parquet` or `orbitals.parquet` | The single additional measurement, when needed. PubChemQC stores Löwdin charges in the orbital record. OMol25 stores them on the frame. |
| `selection.json` and `CREDITS.txt` | Hashes, original input rows, atom mapping for ANI-2x, method and attribution |

The [replay code](../src/atompile/question.py) verifies the requested files and resolves the stored frames. It uses the same tests as the benchmark below. For PM6 vibrations it searches the 24 proper signed permutations of the axes to reproduce the printed molecule and hydrogen counts, then checks the frequency band from the stored spectrum. It does not repeat the electronic structure calculation.

The [complete v1 replay](../reports/question-replay.json) recovered the ordered answers for all 2,955,770 corrected questions. It followed 2,971,283 references to physical frames and 889,549 additional measurements across 2,398 input objects. Some questions compare two calculations. Repeated references count separately. The 44,041 ANI-2x force questions use the independent archive. To check a second copy, use the [verification script](../scripts/check_questions.py) with the v1 report as the reference.

```sh
python scripts/check_questions.py artifacts/snapshots/v1/atompile --sha256 "$PARENT_SHA" \
    --report artifacts/checked-questions.json --compare reports/question-replay.json
```

### Reproduce the frozen model benchmark

The optional `science_examples` configuration is a compact, self-contained copy of the science part of the model benchmark. A row holds the original question, the complete atomic frame or both frames in presentation order, and any corresponding density, population or phonon record. It repeats material available elsewhere in AtomPile. Do not count these duplicates toward pool size or concatenate this split with the full pool for evaluation.

```python
from datasets import load_dataset
from atompile.evidence import check_row

ds = load_dataset("artifacts/snapshots/v1/atompile",
                  "science_examples", split="train", streaming=True)
for row in ds.take(3):
    frame = row["frames"][0]
    print(row["task"], frame["formula"], frame["method"], frame["pbc"])
    print(row["prompt"])
    check_row(row)
```

For learning, pass only `prompt` and the available `actions`. The frame and measurement columns contain answers. `stage` is `trial` or `continuation`. The first stage has no science test partition, and its training rows are reused in the second stage. `ordinal` recovers the position in that stage's frozen split. Records in this configuration are ordered by source for locality. Shuffle within the selected split during training. Join `lock_id` to the inventory for the original object, citation and digest.

The [verifier](../src/atompile/evidence.py) matches the displayed atoms to full-precision positions and periodic images, reuses the printed order when neighbors are tied within 10⁻⁸ Å, and accepts signed and canonical representations of 0.000. It checks angles with the cross and dot products, allowing up to 0.000002 degrees difference from arccos rounding for nearly collinear vectors. It uses exact labels, including the choice order and force direction after rotation. A second run can repeat the checks on just the compact folder or the dataset snapshot. This checks how faithfully AtomPile represents a calculation. It cannot establish the accuracy of the upstream method.

| Frozen science partition | Questions | Distinct source frames | Atomic sites in those frames | Sources |
| --- | ---: | ---: | ---: | ---: |
| Training | 37,201 | 39,597 | 1,550,545 | 50 |
| Validation | 1,652 | 1,673 | 57,011 | 31 |
| Test | 2,502 | 2,691 | 72,446 | 35 |

The [independent replay](../reports/science-evidence.json) verified all 41,355 frozen questions using the physical rows as stored. See the [ANI-2x audit](#independent-alignment-with-the-authors-archive) before using these labels to train a new model.

A source frame here counts one object and original row ID. The same geometry can occur in more than one upstream calculation. Energy questions have two frames. Repeated references within a partition count once in this table.

Before model selection restrict the builder to `--splits train validation --dest .local/evidence-pilot`. Run the following after selection. Include `--frozen .local/trial --evidence artifacts/atompile/evidence` when packaging.

```sh
python scripts/science_evidence.py
python scripts/science_evidence.py --verify artifacts/atompile/evidence --report reports/science-evidence.json
```

### Try the science questions in a browser

Use the validation version for 1,652 practice questions without predictions. The test version has 2,502 questions with the measured evidence and the three GPT-OSS prediction files. Both require the complete evidence folder and the full AtomPile snapshot to build. Once built, each works offline. The default checks every answer against the [aligned score key](#score-a-new-model) and reads the original ANI reference vectors from the matching shards. The historical version only needs the evidence and predictions.

Choose **Label check → Changed keys** to find the three corrected test items or the single corrected validation item. Reveal the answer to inspect the original and aligned vectors, both site indices and the earlier answer. Open the file with `#corrected` to start on those questions, or append `#` and a prompt ID to start at that item.

```sh
python scripts/science_view.py artifacts/examples/atompile-validation.html --validation-preview
python scripts/science_view.py artifacts/examples/atompile.html
python scripts/science_view.py artifacts/examples/atompile-historical.html --historical
```

Choose a task and answer a question, or reveal the answer. Inspect the original prompt to see exactly what the model received. For local tasks the center is at the origin and the ordered neighbors are in the frame printed in the prompt. A repeated index can refer to another periodic image. For energy comparisons inspect both structures. The diagrams use the underlying coordinates, which have more precision than the prompt. The menu probability conditions on the legal answers. The separate mass is the probability the unconstrained model put on that menu.

The builder checks the source coordinates and original answer, hashes of all three prediction files, prompt IDs, split, labels and original mean accuracy across tasks. It then projects each relevant force into the prompt basis after matching the atom with the authors’ index. All 53 ANI-2x test forces and six validation forces matched the saved reference. The three corrected test answers change overall correct counts from 685 to 684 for the original checkpoint and from 1,340 to 1,339 after self-play. The supervised checkpoint stays at 1,346. The file contains answers, even before they appear on screen. Keep it out of training and serve it only where test access is appropriate.

## Comparing computational methods

The public catalog includes one no-salt CHNOPS F Cl 300 subset each from [PubChemQC PM6](https://huggingface.co/datasets/molssiai-hub/pubchemqc-pm6) and [B3LYP](https://huggingface.co/datasets/molssiai-hub/pubchemqc-b3lyp). Together these 298 files account for 982,670,445,503 bytes in the lock. The distributions overlap by molecule. The purpose of using both is to compare electronic properties at the same geometry. Sample by compound ID across both calculations to preserve matched pairs even though the file ranges differ.

```sh
atompile fetch pubchemqc --max-gb 983 --reserve-gb 100
atompile build pubchemqc --workers 3 --reserve-gb 100
python scripts/compare_pcq.py --dest artifacts/atompile/method-pairs
python scripts/check_spectra.py --pairs artifacts/atompile/method-pairs
```

A match needs a shared CID, the same ordered element list, net charge and multiplicity, and a maximum site displacement of 0.001 Å. A missing charge vector stays null. For an accepted vector the sum must be within 0.03 e of the declared charge. A frontier orbital must match its energy ladder and supplied summary. Energy and dipole entries with the `_native` suffix retain source values until their unit conventions can be independently resolved. The vibrational question uses the lowest reported PM6 mode, skips band boundaries and encodes the hydrogens by their nearest heavy atom. Its small-molecule filter, sampling and unit conventions matter when comparing models.

To include these comparisons at release time, pass `--pairs artifacts/atompile/method-pairs --spectra reports/spectra.json` to the packager. The packager checks hashes for every referenced frame and orbital file. Use `--frozen .local/trial` to include the exact science prompts from both training stages. Some of these prompts may also occur in later curriculum builds.

The [orbital audit](../src/atompile/spectra.py) checks the frontier energies in the [publications for PM6](https://arxiv.org/abs/1904.06046) and [B3LYP on PM6 geometries](https://arxiv.org/abs/2305.18454). The worked B3LYP water entry on page 47 matches the archive at CID 962, including its HOMO, LUMO, gap, dipole and total. Its geometry agrees with the PM6 record to within 0.00001 Å. The [Gaussian reader](https://github.com/cclib/cclib/blob/v1.7.2/cclib/parser/gaussianparser.py#L1114-L1159) converts molecular orbital energies to [eV](https://cclib.github.io/data.html). Each audited frontier value and gap should be within 10⁻⁸ eV of an integer multiple of 0.0002721138505 eV, corresponding to a source step of 10⁻⁵ Hartree and the [historical parser conversion](https://github.com/cclib/cclib/blob/master/cclib/parser/utils.py). Keep the original floats. Applying the conversion again would be a unit error. The audit covers the three orbital fields only.

As a reuse example, fit a slope and intercept predicting the B3LYP gap from the PM6 gap on the matched singlet, single-channel training data. Compare against using the source gap directly and using the training mean. The split groups reduced compositions. This measures transfer between calculations. Neither represents an experimentally measured optical gap.

### Measured across the two complete collections

Each method contributed 149 source objects. All 3,065,769 retained B3LYP structures had a PM6 match at the same CID, charge, multiplicity and ordered elements, covering 117,107,821 atomic sites. Maximum site discrepancy was 0.000161 Å after rounding upward. Mean absolute Mulliken charge difference, averaged first within a molecule, was 0.05177 elementary charges. The [final orbital check](../reports/spectra-final.json) found no conversion residual larger than the tolerance across 18,395,367 frontier values. These counts refer to the retained compositions and sampled background.

Fit on 2,547,427 matched records. With both inputs and outputs in eV, the fitted estimate is `0.894963 × PM6 gap − 2.656681`. Another 265,254 records formed the validation split. The remaining 253,088 test records span 2,468 reduced compositions.

| Prediction for B3LYP | Test MAE (eV) | Test RMSE (eV) | Within 0.5 eV |
| --- | ---: | ---: | ---: |
| Direct PM6 gap | 3.629 | 3.643 | 0.0% |
| B3LYP training mean | 0.869 | 1.077 | 34.0% |
| Linear calibration | **0.228** | **0.304** | **92.3%** |

For the measured release, the comparison folder is `artifacts/atompile/pairs-final`. The final report is `reports/spectra-final.json`. The two-parameter calibration uses these records independently of the model-selection experiment.

## Assembly study

The [assembly experiment](synthesis.md) records both the physical trajectories and their reuse for different goals. Use the following commands with the completed data. The initial nominal package can be made on the teacher host. The full version checks the actual assembly training and simulation code on the fitting host. The fitting host needs a copy of `runs/synthesis/teachers` and the frozen questions.

```sh
python scripts/assembly_tables.py --nominal --dest artifacts/atompile/assembly-supervision
python scripts/assembly_tables.py --dest artifacts/atompile/assemblies
python scripts/tooth_tables.py
```

Pass `--assembly artifacts/atompile/assemblies --teeth artifacts/atompile/teeth --machines` to the release builder. The motion table for the supervised stage includes each proposed pair once. Six ratings with different objectives or load limits reuse the same physical comparison. The public questions have no target outside train. The [data card](../cards/atompile.md#optional-joint-rotor-design-study) describes how to reconstruct each placement and find its competitors. Use the `assembly_parts` records for joint design and `rotor_edits` for the four-arm study. They use two slightly different sources of geometry.

Across the two CPU builds, the 6,912 training prompts, their targets and every field of the 36,864 physical training measurements matched exactly. Recalculating the labels gave seven reference scores and three winner scores within 1.11 × 10⁻¹⁶ of their saved values. The release carries the original values. The exporter requires identical winning programs and measurements and permits at most two floating-point spacings in the recalculated score. Of 221,184 ratings, 29 nonwinning entries in the finished tables differed from the earlier CPU export, by at most 2.22 × 10⁻¹⁶.

For the follow-ups on this assembly, use `--endurance artifacts/atompile/endurance --mount-game artifacts/atompile/mount-game --confirmation artifacts/atompile/confirmation` with the tooth study. The [stress game](../cards/atompile.md#optional-load-and-alignment-game) combines a different placement grid, adversarial group weights and a new evaluation. The [integration checks](../cards/atompile.md#optional-integration-sensitivity) keep the original evaluation cases fixed. The [crossover confirmation](../cards/atompile.md#optional-crossover-confirmation) uses new operating conditions after nominating another fleet member.

### From a program to its atoms and contacts

Use the same geometry in a graph model or a molecular viewer. The reader verifies the manifest and the tables it opens. It uses the 88 edited rotors in `assembly_parts` directly. It needs no CAD download, trained weights or compiled simulator to build the graph.

```sh
PILE=artifacts/snapshots/v1/atompile
atompile pair "$PILE" artifacts/proposal --table assembly_prompts --row 0
atompile pair "$PILE" artifacts/intact --table assembly_prompts --row 0 --codes 000 100 204 303 400
atompile pair "$PILE" artifacts/loaded --split test --row 125
```

Add `--sha256` with the expected manifest digest when copying a snapshot. Each command writes a new directory. Rows are zero-based in the named split and configuration of that particular snapshot. Keep its manifest digest, table, split and row together. `record.json` also includes the request key, applied program and original row. Inspect `pair.xyz` for coordinates or `pair.mol` for a V3000 connection table.

| Table | Pose |
| --- | --- |
| `assembly_prompts`, `library_prompts`, `powered_prompts` | Nominal mount before seating. Use five legal codes, or omit them to inspect the training target. AtomPile Machines includes `assembly_prompts`. |
| `assembly_motion`, `assembly_edits`, `library_motion` | Actual start tooth, center and axial errors and recorded equilibrium phase. A failed seating returns only the requested registration. |
| `powered_motion` | The same convention with both rotors free to accelerate and the translating support initially at zero displacement. |

For a model that predicts whether an installation will succeed, start with `program` and supply its own proposal. The positions reconstructed by `measured` include information from the simulator. Using those as the proposed design would leak the result of seating. When evaluating a menu policy, restrict proposals to `programs` on the same row. The geometry API accepts other legal programs for independent exploration.

```python
import numpy as np
from atompile.rotors import Rig

rig = Rig("artifacts/snapshots/v1/atompile")
request = rig.row("assembly_prompts", "train", 0)
candidate = rig.program(request, ["000", "100", "204", "303", "400"])
g = candidate.graph()

# Covalent bonds are distinct from the edges used by the rigid contact model.
print(g["positions_angstrom"].shape, g["bonds"].shape, g["contact_index"].shape)
i, j = g["contact_index"].T
force = np.zeros_like(g["positions_angstrom"])
np.add.at(force, j, g["force_on_follower_ev_a"])
np.add.at(force, i, -g["force_on_follower_ev_a"])
print(force[int(g["driver_count"]):].sum(0))  # net contact force on the output
```

Reuse the same rig to cache shapes. For batches use `rig.table("assembly_motion", "train").iter_batches()` and pass a row dictionary from `batch.to_pylist()` to `rig.measured`. The output uses zero-based indices, driver first. `geometry.npz` includes coordinates, body coordinates, element numbers, bond edges, original site indices, deleted sites and cap attachments. A source index of −1 marks a new hydrogen. Each cap attachment identifies the retained parent and deleted neighbor in that rotor's source. `contacts.npz` gives one directed edge per cross-rotor interaction inside three pair diameters, its distance, diameter, energy and force on the follower. These are the switched, short-distance-clamped interactions of the [rigid screen](../src/nanollm/gears/contact.c). They omit internal stresses and chemical reactions. Avoid treating them as electronic-structure force labels.

To recompute a measured row, compile the kernels and use a new folder.

```sh
sh scripts/build-contacts.sh
atompile pair "$PILE" artifacts/replay --split test --row 125 --replay
```

The replay solves for a starting phase independently. It saves `motion.npy` when integration starts, with column names and numerical differences in `record.json`. The geometry files always describe the archived start. The replay uses its own start. For example, row 125 of `assembly_motion/test` places 22,612 atoms and 34,178 bonds at a measured offset of −2.583347 Å. The initial pose has 19,157 cross-rotor contacts. Scores near a boundary can change across compilers. Use [the audit script](../scripts/check_pairs.py) to compare the portable calculations with native kernels on a fixed sample including completed and failed trials.

#### How reproducible is a fresh simulation?

The [Spark](../reports/pair-replay-spark.json) and [Mac](../reports/pair-replay-mac.json) checked 317,544 mountings and 169 initial contact graphs from 88 rotor variants. The script then integrated the first held-out example in each group of gear pair, motion status, start, refinement and panel. This deliberately includes rare failures. These 88 tests cannot estimate the disagreement rate across the full set.

- All 88 matched the archive on the Spark at the reader's comparison tolerances. On the Mac 69 matched and 19 differed on at least one field. Three of the latter changed a discrete result. The three all came from the fixed-speed library, with the motor starting from rest.
- At 10 fs, `library_motion/test` row 2343 had 9.45 nN peak force on the Mac and 15.17 nN on the Spark. The former passed the 10 nN limit and the latter failed. The other two disagreements involved early termination. Row 5343 completed on the Mac and collided on the Spark. Row 6911 did the opposite. Both rows failed on both computers.
- In a separate 4:1 check the [Mac](../reports/reducer-replay-mac.json) and [Spark](../reports/reducer-replay-spark.json) verified 5,120 mountings and repeated ten motions. The only discrepancies were small numerical differences on the Spark for row 4223. Both recorded a slip.

To investigate the three library cases, start each from its original shaft registration and recompute seating. The starting phases agreed. Here is the measured peak force for row 2343.

| Time step | [Mac](../reports/step-replay-mac.json) | [Spark](../reports/step-replay-spark.json) |
| ---: | ---: | ---: |
| 10 fs | 9.45 nN | 15.17 nN |
| 5 fs | 16.79 nN | 16.71 nN |
| 2.5 fs | 12.17 nN | 12.68 nN |
| 1.25 fs | 15.03 nN | 12.77 nN |

All three designs failed on both computers at every finer step. The force estimates still vary and row 6911 still disagreed on early termination at 5 fs. Use archived observations to reproduce the original scores. For a new physical claim, check time-step sensitivity and retain disagreements. These forced, rigid-body trajectories do not establish performance in hardware.

```sh
python scripts/check_pairs.py "$PILE" --sha256 "$PARENT_SHA" --replay --report artifacts/pairs.json
python scripts/check_pairs.py "$PILE" --sha256 "$PARENT_SHA" --reducer --replay --report artifacts/reducer-pairs.json
python scripts/step_replay.py "$PILE" --sha256 "$PARENT_SHA" --out artifacts/steps.json
```

### Follow an individual atom on the large gears

The S16–S32 experiments use four graphs in `large_parts`. The original 32-pitch speed panel in `large_cycles` stores the initial pose. The 14.4 ns follow-ups in `long_drive` and `large_motor` also store poses along the trajectory. For these tables the default split is `diagnostic`.

```sh
PILE=artifacts/snapshots/v1/atompile
atompile pair "$PILE" artifacts/initial --table large_cycles --row 0
atompile pair "$PILE" artifacts/third-turn --table long_drive --row 0 --step 720000
atompile pair "$PILE" artifacts/free-output --table large_motor --row 0 --step 720000
```

`--step` is the actual integrator step. Only archived steps can be exported. Omit it for the initial pose or add `--replay` to recompute the full motion from the beginning. Replaying a drive retains the archived geometry at the requested step and reports any differences in the newly simulated trajectory. The sample spacing changes with the time step and the final sample may correspond to early termination. To follow one site at all recorded times, reconstruct the output body and select the same site each time.

```python
from atompile.rotors import LargeRig

rig = LargeRig("artifacts/snapshots/v1/atompile")
row = rig.row("large_motor", "diagnostic", 0)
for point in row["samples"][::80]:
    pose = rig.measured(row, step=point["step"])
    output = pose.mesh.follower
    placed = output.placed(pose.pose[1], [pose.pose[2], 0, pose.pose[3]])
    print(point["time_ps"], placed.xyz[0])
```

A changing span includes the guide's measured displacement. The commanded shaft speed alone cannot reconstruct these coordinates. [Check all saved contacts](../scripts/check_large_contacts.py) by giving the script the snapshot directory and `--sha256`. It recomputes interactions from the CAD-derived atoms for every sample, independent of the trajectory integrator's neighbor list.

The [contact audit](../reports/large-contacts.json) checked all 370,496 samples under prescribed speed and all 371,384 under steady torque. Over 768 runs the largest absolute difference in contact energy was below 4.1 × 10⁻¹³ eV. This checks the recorded poses and the contact calculation. It cannot establish that the mechanical approximation describes a physical device.

### Compare the two drive conditions

[Compare the two drives](../examples/large/motor.html) on the same timeline. `atompile turns` takes the two 14.4 ns measurements from the same installation. Select torque for free angular speeds with a translating output shaft, or fixed speed for the imposed input and fixed shafts. The time control and chart move both machines together. In setup 0 try the wide intact gears with each constraint. They made 3.001 turns under imposed speed and only 0.239 under constant torque. Switch the first machine to the compact pair with two cuts for a comparison at the same load.

```sh
atompile turns "$PILE" artifacts/first.html --setup 0
atompile turns "$PILE" artifacts/turns.html
```

Omitting `--setup` includes all 64 warm installations. These offline files embed the four rotor graphs' site positions and labels, the true shaft angles, displacement and useful work at the recorded times. For drawing, interpolate positions between samples using the unwrapped angles and keep sites rigid relative to their own shaft. Curves count positive travel in the requested direction. Only the stored integration results determine the displayed verdict. Use `atompile pair` for full precision and bond connectivity.

### Compare motion inside the bearings

[Watch the shaft move](../examples/placement/drift.html) in any two of the four sleeves. The [A8x17 crossover](bearings.md#what-kept-the-shaft-centered) tested four placements on the same loaded shaft. Group rows of `bearing_drift` by heating seed. For the first seed, join the input bond graph in `bearing_drift_parts` to `bearing_drift_frames` on `result_sha256`. The positions, velocities and applied forces have shape [atoms, 3] per frame. Fixed sleeve rims have zero applied force. The moving shaft carries an external load. Use these records as diagnostic motion, with explicit constraints.

```sh
atompile drift artifacts/snapshots/v1/atompile artifacts/shaft.html
```

Use `--sha256` with the dataset manifest digest for a pinned replay. This reconstructs the four trajectories from the Parquet records and checks the shaft's center, angular momentum and moment of inertia independently. The side-by-side player shows the first seed and the peak drift of each of the other seven seeds.

### Reproduce the six choices on a held-out assembly

The [paired tooth study](synthesis.md#does-the-corrected-self-play-model-generalize) compares supervision and self-play at their own chosen mountings. Use `assembly_edit_fields` to experiment with a different way of ranking programs offline. Only three choices per checkpoint have outcomes. A new choice outside that set needs a simulation. See the [column guide](../cards/atompile.md#correcting-how-often-the-teacher-shows-a-tooth-cut) for probability order, controls and split rules. Both tables are test only.

```python
from collections import defaultdict
from datasets import load_dataset

rows = load_dataset("artifacts/snapshots/v1/atompile", name="assembly_edits", split="test")
credit = defaultdict(list)
for r in rows:
    if r["panel"] == "fresh" and r["rule"] == "adjusted":
        key = (r["request_id"], r["policy"])
        credit[key].append(r["delivery_fraction"] if r["admissible"] else 0.0)
assert len(credit) == 256 and all(len(v) == 4 for v in credit.values())
keys = {request for request, policy in credit}
delta = [sum(credit[q, "self_play"]) - sum(credit[q, "supervised"]) for q in keys]
print("Mean delivery difference in percentage points", 100 * sum(delta) / (4 * len(keys)))
```

To prepare these files on the experiment host after both studies, run the following. The checker reads only site counts, menus, predictions, physical records and provenance. The first command is also usable before the fresh panel. It writes temporary tables for the original grid.

```sh
python scripts/edit_tables.py --original
python scripts/edit_tables.py
python scripts/edit_tables.py --verify
```

For a custom release pass `--edits artifacts/atompile/edits` alongside `--library artifacts/atompile/library`, `--assembly artifacts/atompile/assemblies` and `--machines`. The reader checks the 768 original controls against `assembly_motion` and the 1,024 new controls against `library_motion` before including the tables.

### Compare the same menu under two motor constraints

The [steady-torque study](library.md#compare-the-trained-policies-on-both-motors) keeps the program library and changes the dynamics under evaluation. Read its [four configurations](../cards/atompile.md#the-same-designs-under-constant-torque) alongside the original tables. For a controlled transfer experiment, take a single proposal from either policy and look up that index in both `library_scores` and `powered_scores`. Filter the first table to in-library actions. Evaluate the two policies on paired requests within each environment. Absolute reward values use different definitions across environments.

When preparing a custom snapshot, add `--powered artifacts/atompile/powered` to the same assembly and library arguments. The builder regenerates actions on the original menus and compares the result with the measured programs on all 128 requests. It checks the six-way reuse of supervision data, motion and scores from the compressed blocks, and every paired payoff.

### Test transfer to a larger output gear

The [4:1 benchmark](four-to-one.md#test-a-new-policy) is a separate set of fixed installations with 16 pairs of tooth edits. The [four reducer tables](../cards/atompile.md#four-to-one-transfer) use the same site-to-source mapping as `assembly_parts` and the same motion columns as `powered_motion`. Use `atompile.rotors.ReducerRig` to reconstruct measured poses from a full snapshot. Only the eight parts for this test are required.

To compare all 16 cuts over the 64 installations, use the full snapshot or copy its manifest, `reducer_parts` and `reducer_motion` tables and the `protocol.json`, `sealed.json` and `report.json` files under `provenance/reducer/`. The following command checks the work and pass criteria, rebuilds the paired comparison and exports an offline guide.

```sh
atompile reducer artifacts/snapshots/v1/atompile artifacts/reduction.html
```

Select an input and output cut to see how far the output turned at each installation. Select an installation to compare the 16 designs there. [All programs failed](four-to-one.md#where-did-the-output-stop), so the viewer shows travel and work alongside the verdicts. The four zero-based trial rows lead back to the same coordinates through [`atompile pair`](#from-a-program-to-its-atoms-and-contacts). Use these results only for evaluation.

### Learn a correction from a motor reading

[Commissioning](commission.md) uses new installations of the known S16–S32 pair. Use `commission_prompts` for the initial readings and `commission_motion` to score the 18 alternatives. A 32-pitch training run and a 96-pitch test run have different horizons. The `read` rows are short observations of the unchanged installation. Hide the simulator-only settings and later responses at inference. Use `commission_duels` to recover individual matches against the evolving policy and earlier snapshots.

## Independent real-space check

[Materials Project](https://doi.org/10.1063/1.4812323) distributes parsed [VASP files via AWS Open Data](https://docs.materialsproject.org/downloading-data/aws-opendata). The optional reader pairs files from the same calculation by task ID. It uses anonymous HTTPS and saves its own lock, raw objects and reduced measurements under `.local/research/materials-project`. These files are excluded from the release, the training tasks and the main catalog totals. Review the [applicable terms](https://materialsproject.org/about/terms) and the upstream ELFCAR warning before using the measurements elsewhere.

```sh
python scripts/paired_fields.py lock
python scripts/paired_fields.py fetch --count 48 --jobs 2 --max-gb 1 --reserve-gb 10
python scripts/paired_fields.py build --count 48 --workers 2
```

Selection is limited to the first 70,000 listed localization objects, intersected with four charge-file prefixes. Empty objects and pairs above 60 MB are excluded. The remaining IDs are ordered by a deterministic hash. This size and prefix selection can bias the set toward smaller cells and particular calculation campaigns. Refreshes can change IDs or tags. Preserve the lock used in any run.

The reader verifies 8 MiB multipart object digests when present and records independent SHA-256 receipts. It checks the two structures, site occupations and cell matrices and requires an integrated pseudocharge within 0.03 electrons of an integer. Cartesian and fractional positions must agree. It retains signed densities, including negative values around some cores, and flags negative intersite values. It enumerates periodic images including self-images and interpolates both grids at matched intersite midpoints. The sites are nearby pairs within 4 Å. Geometric proximity alone does not establish a bond.

For [CHGCAR](https://www.vasp.at/wiki/index.php/CHGCAR), the array mean gives the cell electron count and dividing each value by the cell volume gives electrons/Å³. For [ELFCAR](https://www.vasp.at/wiki/index.php/ELFCAR), the arrays are dimensionless and must be read in the stored order. The second localization array is a separate spin channel even if the serializer calls it `diff`. No extrapolation from this auxiliary check to rotating machine losses is implied.
