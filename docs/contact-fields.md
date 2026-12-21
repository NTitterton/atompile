# Can atomic contact forces help place a pair of gears?

The [coordinate policy](full-turns.md#what-if-each-code-is-converted-to-a-physical-position) knows the radii, tooth counts, load, spacing, axial offset and tooth register. Two placements that look similar in those numbers can bring very different atoms into contact. Could a policy learn to choose more reliable positions if it could also inspect the static interaction between the **actual CAD rotors**?

This is an additional [prospective comparison](../configs/contact-fields.json) on the Full Turns schedule. The earlier [five-choice example](robust.md#did-complete-cycle-self-play-help) motivated the question. The new test outcomes are still closed at registration. The existing primary experiments, training arms, reserved requests and scoring rules stay in force.

## What the model can see

Use the `gear_fields` table from [AtomPile v1](data.md). Each of ten gear pairs has a 25 by 13 grid of center spacings and axial offsets. Each point gives three relative tooth registers, for **9,750 mountings**. The static scan samples twelve angles per tooth across the whole joint repeat. Every angle contains 49 possible errors in the relative phase of the shafts. These are evaluations of a contact model at fixed poses. There is no load, trajectory integration, shaft motion measurement or pass label in the input field.

Take five phase errors at −0.24, −0.12, 0, 0.12 and 0.24 tooth. At each error reduce the angular sequence to 12 values.

| Signal | Reduction across the repeat |
| --- | --- |
| Minimum atom separation divided by pair contact diameter | Smallest value, mean and fraction below 0.68. Cap large separations at 1.5 for the first two measures |
| Interaction energy | Mean and standard deviation |
| Resultant force magnitude | Mean and maximum |
| Signed follower torque | Mean and standard deviation |
| Torque along the nominal gear motion | Root mean square, largest absolute value, root mean square change between adjacent angles including the wraparound |

If the input rotates by `dα`, the ideal output rotation is `−r dα` for tooth ratio `r = input teeth / output teeth`. The generalized torque along this path is therefore `τin − r τout`. Form this difference before scaling. Use `x / (s + |x|)` for energy, force and torque with reference sizes of 1 eV, 8 nN and 810 pN nm. This bounds the effect of atomic overlaps. Use population standard deviations. Round the resulting 60 values once to millionths.

## What changes in training?

Use the same printed brief, 75 allowed placements and shared [coordinate network](../src/nanollm/posttrain/coordinate_policy.py). Include the original observation of the central placement in every arm. Add one projection from the 60 field values to the 64 hidden units for each action. Initialize all 3,840 additional coefficients to zero, so the first predictions are unchanged. Fit coefficients using the same optimizer, seeds and examples as before.

| Policy | Printed geometry | Frozen GPT-OSS state | Additional information |
| --- | --- | --- | --- |
| `spatial` | Yes | Yes | None |
| `field` | Yes | Yes | Static interactions at the proposed mounting |
| `mean` | Yes | Yes | Identical average of all 975 placements for that pair, on every action |
| `geometry` | Yes | No | None |
| `contact` | Yes | No | Static interactions at the proposed mounting |

The `mean` comparison separates recognizing a gear pair by its field from recognizing the proposed mounting. It uses the full static grid for that pair, including on new meshes. The `contact` comparison tests whether the prompt state contributes anything given the same candidate geometry and contact values. None of these policies has access to further short simulations at inference. The static grid has an upfront evaluation cost, shared across repeated requests for the same rotors. Editing a tooth requires a new scan.

## Decide before scoring

Use 4,800 training prompts for supervised fitting followed by the other 4,800 play prompts for independent self-play and direct-reward branches. For each objective use the last epoch and average the three probability distributions. Resolve ties after rounding to ten decimal places, favoring the earlier placement. Retain every seed’s own decisions. Repeat the fits with the [short and complete-cycle targets](full-turns.md) separately.

The primary estimate is the difference in mean delivery between `field` and `spatial` after full-cycle self-play on the **336 reserved requests**. One position must serve all four conditions. Count failures as zero delivery and weight requests equally. Resample within the same 24 gear, load and pitch cells in pairs 8,192 times and report the 5th and 95th percentiles. Include common successes, failures, changes by gear pair and sensitivity to equal cell weight.

Treat the other comparisons, results for all 960 requests, the short-training arms and the [seven-option exam](disjoint-turns.md) as secondary. For the last one use the highest scoring eligible code with the same probabilities and tie order as the full menu. This removes earlier long trajectories from the measured actions. The static fields, machine families and earlier short trials remain familiar. Three held-out gear pairs cannot establish transfer to arbitrary structures.

## Use the contact data

The [Gear Screens download](data.md#inspect-a-mounting) pairs every interior mounting with twenty approximate motions. The [compressed observations](../examples/drive/contact-fields.parquet) occupy 1,403,145 bytes. Each row gives the gear pair, center spacing and axial offset in Å, tooth register and a list of 60 signed 32-bit integers. The five blocks of 12 follow the phase order above. Divide by one million. The file stores the measure names and phase errors as schema metadata. The data use [CC BY 4.0](../RELEASE.md#licensing-and-attribution) for new measurements and retain the [CAD credits](../third_party/Diamond_Machine_Parts.LICENSE).

```python
from nanollm.gears import contact_fields as fields, turn_exam

scan = fields.Fields.load(
    "examples/drive/contact-fields.parquet",
    sha256="79618ddd3a11b8aa98c13213be7364816af92f5650b1bb945bc65d0e8ad3a314",
)
question = turn_exam.questions()[0]
features = scan.batch([question["prompt"]], centroid=False)
print(question["mesh"], features.shape)
print(dict(zip(fields.MEASURES, features[0, 0, 24:36], strict=True)))
```

The last line displays the twelve measurements for the first code at zero phase error. The [mapping audit](../reports/contact-addresses.json) recovered all 820,800 addresses from the printed questions. There are 7,590 distinct mountings across the menus. Supervision and play each use the same 3,795 mountings. Validation and test use 1,518 and 2,277 on different gear pairs.

## Rebuild from the raw fields or CAD

The 30 Parquet shards with static measurements are available independently of the full dataset. With the [Hub extra](../RELEASE.md#download-selected-tables), the three splits and associated manifests and notices take 2.483 GB. This downloads only the required tables.

```sh
python scripts/download_tables.py --table gear_fields train --table gear_fields validation --table gear_fields test --limit-mb 2500
python scripts/field_summary.py --snapshot artifacts/tables/atompile --verify
```

Both machines obtained the [same 585,000 values](../reports/contact-fields.json) from **8,307,000 fixed poses**. With the native contact kernel built, a separate [CAD check](../scripts/field_cad.py) reads the original rotor files and recomputes the interactions. The default check takes the center and two opposite corners for every mesh and register. Both computers reproduced the 5,400 values for these 90 placements exactly.

The [exhaustive run](../reports/contact-rebuilt.json) on the Mac rebuilt all 9,750 placements from the six rotor drawings. All 585,000 summaries matched the released table at its stored precision of one millionth. A [portable check](../tests/test_contact_fields.py) on both hosts reconstructed the ten mesh digests from the public data. The table is a compact description of the prescribed rigid contact model. It cannot certify the forces against electronic structure calculations.

```sh
sh scripts/build-contacts.sh
python scripts/field_cad.py
python scripts/field_cad.py --all --out runs/rebuilt-fields.json
```

## Did the contacts help in short validation?

**Yes on both pairs, with qualifications.** All these policies saw the same initial trial. Using the actual contact values for each choice raised mean delivery for the GPT-OSS self-play model from 33.74% to **41.01%** on 384 validation requests. Assigning a single average field to every placement reached only 34.29%. The model with contact features and no prompt vector led on mean delivery. The same smaller architecture after supervision had the most requests passing all 36 checks.

| Inputs and training | B8–S16 delivery | B8–S8 delivery | Overall | Passes / 13,824 | All 36 / 384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS and geometry, self-play | 19.00% | 48.49% | 33.74% | 6,182 | 2 |
| GPT-OSS and average field, self-play | 19.57% | 49.00% | 34.29% | 6,289 | 2 |
| GPT-OSS and contacts, supervised | 20.52% | 56.88% | 38.70% | 7,215 | 13 |
| GPT-OSS and contacts, direct reward | 21.32% | 58.31% | 39.82% | 7,490 | 20 |
| GPT-OSS and contacts, self-play | 23.69% | 58.34% | 41.01% | 7,732 | 17 |
| Geometry alone, self-play | 19.64% | 54.11% | 36.87% | 6,697 | 3 |
| Geometry and contacts, supervised | 22.11% | 61.12% | 41.62% | 7,804 | **35** |
| Geometry and contacts, direct reward | 23.28% | 61.24% | 42.26% | 7,958 | 34 |
| Geometry and contacts, self-play | 24.05% | 61.30% | **42.68%** | **8,027** | 30 |

The GPT-OSS self-play policy used 47 distinct placements by code with contacts and nine without. The individual seeds with contacts delivered 41.02%, 40.37% and 40.93%. All perfect requests in every row were on B8–S8. A failed measurement gives zero delivery. These are **two-pitch validation results** on two known validation pairs. We kept all policies for the separate complete-cycle evaluation.

The [27 training runs](../reports/field-short-fits.json) used 10,800 optimizer steps and 5,529,600 self-play games. The [receipt](../reports/field-short.json) includes every validation score. Both hosts reconstructed the same [100,800 decisions](../reports/field-short-choices.csv.gz) including the original controls, all seeds, the averages and the seven-choice subset. This count includes multiple decisions on each request. With the original prompt and state cache and the corresponding coordinate fits, reproduce them in this order.

```sh
python scripts/field_positions.py
python scripts/field_fit.py short
python scripts/field_fit.py short --verify
python scripts/field_choices.py short
```

## Did the contact at the proposed position matter?

**Yes.** The [full-turn comparison](../reports/field-evaluation.json) on 336 reserved requests changed the static input to a GPT-OSS selector. The league with a contact description at each candidate gained **5.84 percentage points** of mean delivery over the same league with only the physical coordinates. The paired 90% interval was **4.49 to 7.23**. Supplying the same mean contact features for every position on the pair gained just 0.12 points over coordinates.

| League inputs | Mean delivery | Passed / 1,344 | All four / 336 |
| --- | ---: | ---: | ---: |
| Positions, GPT-OSS | 13.54% | 283 | 45 |
| Positions, GPT-OSS and pair average | 13.66% | 284 | 46 |
| Positions, GPT-OSS and local contacts | 19.38% | 396 | 67 |
| Positions | 18.54% | 378 | 64 |
| Positions and local contacts | 19.84% | 407 | 65 |

Local contacts gained 130 individual passes and lost 17 relative to the GPT-OSS coordinate control. On the 266 common passes, delivery rose from 65.19% to 66.38%. The common passes contributed 0.24 points to the overall change, the gains 6.24 and losses −0.63, before rounding. H16–S16 improved from 39.79% to 56.40%. S8–H16 rose from 0.82% to 1.72%. S16–S32 stayed at zero. All 22 extra complete passes came from H16–S16. Weighting cells equally yielded a gain of 7.49 points.

The three contact models with GPT-OSS scored 19.40%, 19.60% and 19.57% in seed order. Their ensemble took the most probable action after averaging probabilities. Over all 960 requests that ensemble gained 5.60 points and 69 complete passes over the coordinate control. The advantage also appeared with short training at 19.75% versus 13.78%, and on [the restricted menu](disjoint-turns.md) with full training at +2.89 points, interval +1.75 to +4.09.

There is stronger evidence here for the local measurements than for any one training method. The league with local contacts and GPT-OSS scored 0.46 points below its counterpart without GPT-OSS. Compared with its own supervision and direct reward, the gains were 0.49 and 0.30 points. Both intervals include zero. These controls expose a weakness of the original selector and a way to improve it. They do not establish generalization beyond these gear pairs.

## Use a trained contact policy on CPU

The checkout and wheel include all three short-horizon policies that run without a prompt vector, the static contact grid and the 960 printed test requests. Run these from a fresh directory with `nanollm` installed. The first three commands use only the core dependencies. The fourth builds a private copy of the simulator with a C11 compiler.

```sh
nanollm turns design --index 43 --policy short-contact-league --top 5
nanollm turns choose contact.json --policy short-contact-league
nanollm turns choose seven.json --policy short-contact-direct --disjoint
nanollm turns simulate runs/first-duel --left short-contact-league --right short-conditional
```

The policy ranked code `102` highest on request 43. The probability is a preference over the 75 actions. It does not estimate the chance of passing a test. The fresh simulation uses a separate [S8–S16 request](../examples/briefs/placement.json) at 360 pN nm and 54 ps per tooth. The contact policy chose `142` at 80.5 Å. The other player chose `242` at 81.0 Å. Both used a 4 Å offset. All eight simulations ended in collisions.

Use `short-contact-sft` for supervision alone or `short-contact-direct` for the direct reward control. As with [other CPU policies](full-turns.md), you can also compare a manual code or append `+screen` to try five candidate mountings. Further short probes cost extra simulations.

Use `full-contact-league`, `full-contact-sft` or `full-contact-direct` to try the same inputs after training with complete turns. The [full-turn export](../reports/field-full-export.json) verified all nine ensembles with both computers. The new policies use the same static contact table.

The [export check](../reports/field-short-export.json) compared the nine ensembles with all 907,200 probabilities from the training code. One preliminary NumPy calculation changed a near tie on one computer. Matching the row order of the linear layers and using log-softmax restored the choice. With the same weights, both hosts reproduced all 15,120 choices across the 384 validation, 960 test and 336 restricted requests. Each export contains a digest of the grid and the order of the three seeds.

## Train from the public files

Use the 758 MB [Machines snapshot](../RELEASE.md#recover-the-exact-v1-files) and the compact field table bundled with the source. Run the following from the repository root with a fresh output directory. No larger model, external service or earlier training checkpoint is needed for this arm.

```sh
uv sync --frozen --extra train --extra hub
. .venv/bin/activate
python scripts/download_v1.py machines
python scripts/fit_coordinates.py runs/contact-league --variant contact
```

This uses the printed prompts and 25,920,000 short trials. The [trainer](../scripts/fit_coordinates.py) fits three seeds, first by supervision and then by playing each seed against earlier versions of itself. Expect 2,400 updates and 1,843,200 games. The output directory contains the weights, a training receipt and two answer files. You can restore the policy independently.

```python
import json
from pathlib import Path
from nanollm.gears import contact_fields, field_picker, turn_exam

run = Path("runs/contact-league")
log = json.loads((run / "training.json").read_text())
fields = contact_fields.Fields.load("examples/drive/contact-fields.parquet", sha256=log["table"])
player = field_picker.FieldPicker.open(
    run / "policy.safetensors", variant="contact", fields=fields, sha256=log["sha256"]
)
q = turn_exam.questions()[42]
answer = player.choose(q["prompt"])
print(answer.code, answer.span_angstrom, answer.axial_angstrom, answer.tooth_offset)
```

On the Spark the new fit reproduced the released `short-contact-league` weights, all 48 epoch summaries and all 1,344 decisions. Independently retraining on the Mac gave 381 of the same 384 validation choices and 941 of 960 test choices. These are agreement rates between fits. The only grades read during this reproduction were those for supervision and play. Use the published weights to reproduce the exact registered policy.

With the separate [Full Turns snapshot](full-turns.md), the same trainer accepts `--variant field` or `--variant mean` to add the frozen GPT-OSS state. Choose `--feedback full` to train from four complete cycles per placement.
