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
