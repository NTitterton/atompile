# Which combinations of elements reached GPT-OSS?

[**Look up a formula**](../examples/data/formulas.html) · [Show all carbon and hydrogen ratios](../examples/data/formulas.html#C2H4) · [Compare boron nitride ratios](../examples/data/formulas.html#BN)

The [source guide](data.md#which-sources-supplied-the-training-examples) counts frames and questions. Here we count **reduced formulas** and **sets of elements**. Ethylene (C₂H₄) and propylene (C₃H₆) have one reduced formula (CH₂). Acetylene (C₂H₂) has a different reduced formula (CH), but uses the same elements (C and H). All three can have many structures and measurements.

The v1 pool splits by reduced formula. It keeps cells with the same proportions together even if the atoms change places or the cell repeats. Separately reserved studies go to audit. The [index](../reports/geometry-index.json) found zero exact ordered geometries shared by the ordinary pool and audit. The [model selection check](../reports/science-sources.json) found zero shared formulas, ordered geometries, source addresses or question IDs between fitting, validation and test.

## How much variety is there?

The ordinary pool covers **2,491,925 formulas**. Counts are uneven. In training, 983,409 formulas have a single frame. The 1,286 most frequent formulas account for half the frames. A source with many near-identical steps can supply many frames for a single formula.

| Split | Frames | Formulas | Formulas for half the frames | Element sets | Frames whose element set occurs in training |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 29,947,057 | 2,093,279 | 1,286 | 460,108 | All |
| Validation | 2,963,339 | 199,516 | 121 | 103,847 | 2,894,649 |
| Test | 3,106,572 | 199,130 | 83 | 104,112 | 3,043,595 |
| Audit | 11,945 | 4 | 1 | 3 | 11,945 |

The [report](../reports/formulas.json) includes the concentration of each count. For group frequencies `p`, the effective number is `1 / sum(p²)`. It equals the number of equally frequent groups that would give the same probability of two independent draws matching. Training has 2,093,279 formulas but an effective 1,022 weighted by frames. This is a measure of repetition. Nearby frames, different methods and different molecular structures can all share a formula.

### Carbon, hydrogen and the machines

| Chemistry | Split | Formulas | Frames | Frames with forces | Aligned questions | Placement science | Local force |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure carbon | Train | 1 | 182,891 | 178,041 | 75,470 | 4,429 | 2,522 |
| Pure carbon | Audit | 1 | 580 | 0 | 0 | 0 | 0 |
| C and H, both required | Train | 392 | 1,601,954 | 1,434,357 | 75,810 | 831 | 536 |
| C and H, both required | Validation | 40 | 104,424 | 94,194 | 6,039 | 24 | 42 |
| C and H, both required | Test | 34 | 366,054 | 355,321 | 8,537 | 75 | 36 |
| C and H, both required | Audit | 2 | 11,134 | 11,134 | 0 | 0 | 0 |

The force column sums to the **2,073,047 structures** in [AtomPile Carbon](data.md#train-on-carbon-sites-and-forces). Pure carbon occurs only in training and separate audit calculations. A science test score therefore gives little evidence about performance on new all-carbon structures. Use the [mechanical tests](robust.md) for transfer across rotor pairs and the [reserved trajectories](hydrogen.md) for an independent check of local forces. The examples in those games use separate splits by machine geometry.

Column meanings matter. Aligned questions count the reusable corrected pool. Placement and local force count the examples selected for v1. Only the train rows in those two columns went into optimization. Local force training includes play. The labels and tasks differ across columns, and question counts can overlap.

## How much of the test was unfamiliar?

Of 3,106,572 test frames, 98.0% use an element set also found in some training frame. Exposure in **placement supervision** is much narrower. The adapter saw 37,201 science questions across 20,113 formulas and 15,246 element sets. Of its 2,502 science test questions, 1,257 use a set of elements absent from those 37,201 questions. This uses full frame compositions even where the displayed prompt omits atoms. We cannot infer what the pretrained model saw from this comparison.

| Element set in placement supervision | Questions | Base correct | Supervised correct | After self-play |
| --- | ---: | ---: | ---: | ---: |
| Same task | 902 | 220 | 583 | 589 |
| Other tasks only | 343 | 85 | 161 | 145 |
| Absent | 1,257 | 379 | 602 | 605 |
| **Total** | **2,502** | **684** | **1,346** | **1,339** |

The task mix changes substantially. Of 300 charge questions, 289 used sets already present on that task. The [full table](../reports/science-transfer.csv) keeps the three checkpoints and all task counts. These are correct first answers from the selected self-play checkpoint.

| Task | Same task | Other tasks only | Absent |
| --- | ---: | ---: | ---: |
| Identify an element | 127 / 161 | 54 / 78 | 201 / 261 |
| Largest signed force component | 26 / 155 | 9 / 70 | 55 / 275 |
| Angle interval | 37 / 83 | 16 / 63 | 52 / 174 |
| Count nearby sites | 49 / 97 | 17 / 59 | 65 / 164 |
| Higher midpoint density | 56 / 92 | 21 / 31 | 134 / 197 |
| More positive Löwdin charge | 278 / 289 | 1 / 1 | 9 / 10 |
| Lower energy | 10 / 18 | 18 / 30 | 75 / 152 |
| Phonon stability | 6 / 7 | 9 / 11 | 14 / 24 |

On new element sets, 119 of the 226 additional correct answers over the base model came from identifying elements. Estimating the lower energy was close to an even guess. Across all rows, [giving each test formula equal weight](../reports/science-transfer.json) yields 49.29% correct after self-play, compared with 53.52% per question or 56.33% giving each task equal weight. This is a retrospective description of the existing test. The split by element set was never used to choose a checkpoint.

## Look up a formula

Open `examples/data/formulas.html` locally. It includes 75,326 rows across 5,286 sets of elements. It covers every single element, every two-element combination that occurs, and every combination made only from H, B, C, N, Si and Ge. The complete private `artifacts/formulas/index.html` contains all 506,040 sets of elements in the 24.20 MB file. Both work offline. Choose a measure and a ratio to see its data split. A formula can appear on both an ordinary and an audit row.

From the checkout, use the private 17.8 MB `artifacts/formulas/formulas.csv.gz` and [pinned digest](../reports/formulas.json). The first query combines equivalent ratios. The second combines all ratios with exactly the indicated elements. Zero matches stay visible.

```sh
python scripts/formula_counts.py C C6H6 C2H4 SiC BN
python scripts/formula_counts.py CH C BN SiC --all-ratios
```

`distinct` counts the first occurrence of each ordered coordinate key. `sites` counts all sites including repeated measurements. Each row in the file uses explicit reduced counts in order of increasing atomic number, so a CH₂ ratio is stored as `H2C1`. Use the original [frame query](data.md#export-a-labeled-sample-for-ase) to retrieve coordinates for a formula.

To regenerate the counts from a verified parent, regrade the frozen model predictions and rebuild both lookups, run the following. The two hosts produced the same uncompressed CSV digest and summary using different batch sizes. The second command also requires `runs/continuation/gpt-oss/test`.

```sh
python scripts/formulas.py artifacts/snapshots/v1/atompile
python scripts/science_transfer.py artifacts/snapshots/v1/atompile --out artifacts/formulas
python scripts/formula_view.py
python scripts/formula_view.py --full
```
