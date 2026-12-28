# Choosing a mounting for one installation

The [first selector](drive-selector.md) had to pick one machine for **four** installations. Its 382 training menus shared just 36 different sets of operating conditions. What could a designer do with 1,536 independent training installations and a chance to adjust the shafts once at installation time?

In [Shims](../configs/shims.json) the designer knows the starting tooth, mounting errors, pitch time, load and contact scale before assembly. It picks the adjustment once. The same build must then survive eight starts. A second GPT-OSS-120B policy tries to predict a start that will fail. Neither sees the other's move in advance.

This changes what the designer knows and what the installer can do. Compare policies within this study. A better score here would not establish an improvement to an unadjustable machine.

## What the installer can change

Use the same two rotors for every option. S8 is intact and H16 uses [row mask 963](two-drives.md#how-much-can-the-teeth-change). The three original mountings come from [Two Drives validation](two-drives.md#which-machines-survived-validation). We took the three pre-existing designs with these teeth before reading the blind results. Keep the tooth register fixed within each row.

| Fixed option | Corrected option | Source | Spacing, Å | Axial offset, Å | Register |
| --- | --- | --- | ---: | ---: | ---: |
| A | D | Opening | 82.10 | −2.00 | 0 |
| B | E | Model | 81.50 | −5.75 | 5 |
| C | F | Known | 81.60 | −4.75 | 6 |

Round the measured spacing error to the nearest 0.05 Å and the axial error to the nearest 0.2 Å. Subtract those amounts from the nominal mounting to get D, E or F. For example, a +0.13 Å spacing error and −0.34 Å axial error would change A to D at **81.95 Å and −1.60 Å**. The actual installation still adds the original errors. The resulting positions would be 82.08 Å and −1.94 Å.

This requires an accurate estimate of the two systematic biases. The allowed increments are simulation settings. They do not establish that one can build or fit real spacers to these tolerances.

## What both players learn

The designer chooses A through F. The tester chooses a digit. Under prescribed speed, 0 and 1 are forward and reverse in motion, 2 and 3 forward and reverse from rest. Under steady torque, 4 through 7 follow the same order.

The designer gains half a point if **all eight** starts pass, plus half a point if the tester's chosen start passes. The tester gets the negative. With a uniform tester this gives exactly [the earlier joint score](two-drives.md#what-counts-as-a-win) in expectation. The reported score tests all eight starts equally, regardless of what the learned tester chooses.

Train on the best actions by that joint score for four passes. Keep a supervised copy. Make two more copies and train both for another six passes. One faces a uniform tester, the other a second adapter on the same GPT-OSS-120B backbone. Its initial probabilities are uniform because we subtract the original model's logits for the eight digits. Use the whole six-by-eight outcome table for exact policy gradients. Start from scratch with three seeds. The [study settings](../configs/shims.json) fix the optimizer, regularization, controls and comparison.

Before measuring test outcomes, commit all the decisions. The primary comparison is **self-play minus supervision** at 5 fs. Average the three differences for each installation before bootstrapping whole installations in pairs. Compare with choices from the unmodified model, a uniform tester during training, the strongest fixed and corrected options in training, the 32 nearest training settings, uniform random actions and hindsight. Also check the expected result of randomly reassigning the same choices across installations. A reassigned action D, E or F uses the receiving installation's errors.

## Run the mechanical panels

The [schedule](../src/nanollm/workshop/shims.py) checks both independent draws against each other and the [earlier installation lists](../src/nanollm/workshop/two_drives.py). The repeats keep their original decisions and use the first 32 and 48 test installations. Each design at each site requires eight launches. When the rounded correction is zero in both directions the two corresponding action letters share the same measurements.

| Panel | Installations | Pitches | Maximum step, fs | Distinct builds across panel | Launches planned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,536 | 16 | 20 | 342 | 73,176 |
| Test | 256 | 16 | 5 | 255 | 12,264 |
| Refine | 32 | 16 | 2.5 | 87 | 1,536 |
| Endurance | 48 | 48 | 5 | 117 | 2,304 |

Use the [training checkout with built kernels](../AGENTS.md#checks) and the published Two Drives selection. The runner writes one checked receipt per installation. It resumes at the first missing receipt on the same build. Verification reconstructs the assigned designs and pass decisions and checks the scalar mechanics. It does not reintegrate the trajectory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/shims.py plan
python scripts/workshop/shims.py train --workers 4
python scripts/workshop/shims.py train --verify
```

After committing the predictions, set `SHIMS` to the SHA-256 of `reports/shims-choices.json`.

```sh
for panel in test refine endurance
do
  python scripts/workshop/shims.py "$panel" --sha256 "$SHIMS" --workers 4
  python scripts/workshop/shims.py "$panel" --sha256 "$SHIMS" --verify
done
```
