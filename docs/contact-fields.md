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

The [compressed observations](../examples/drive/contact-fields.parquet) occupy 1,403,145 bytes. Each row gives the gear pair, center spacing and axial offset in Å, tooth register and a list of 60 signed 32-bit integers. The five blocks of 12 follow the phase order above. Divide by one million. The file stores the measure names and phase errors as schema metadata. The data use [CC BY 4.0](../RELEASE.md#licensing-and-attribution) for new measurements and retain the [CAD credits](../third_party/Diamond_Machine_Parts.LICENSE).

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

Both machines obtained the [same 585,000 values](../reports/contact-fields.json) from **8,307,000 fixed poses**. With the native contact kernel built, a separate [CAD check](../scripts/field_cad.py) reads the original rotor files and recomputes the interactions. The default check takes the center and two opposite corners for every mesh and register. Both computers reproduced the 5,400 values for these 90 placements exactly. The table is a compact description of the prescribed rigid contact model. It cannot certify the forces against electronic structure calculations.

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
