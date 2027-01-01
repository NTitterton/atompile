# Can two cuts make a gear work across five loads?

One irregular wheel [passed 119 of 128 starts at 925 pN nm](cut-loads.md#which-gear-kept-working-at-every-load). Only **71** of those starts also passed at the four other brake settings. Repeating a single tooth around the wheel gave **81**. What would a designer pick if it knew from the start that it had to cover all five loads?

## Choose two teeth

Keep the complete gear pair at **115,570.736 Da**, the shaft spacing at 81.5 Å and the axial offset at −5.75 Å. A 16-character drawing specifies the shape at every tooth on the driven gear. Each digit selects one of [four cuts](indexed-motion.md). The driver stays fixed. Two sites are blank. Return the cut at X followed by the cut at Y.

| Drawing | Answer | Completed gear |
| --- | --- | --- |
| `21X1011122020Y31` | `21` | `2121011122020131` |
| `X00000000000Y000` | `03` | `0000000000003000` |

These examples explain the syntax. The first reproduces a known wheel. Every legal answer produces a particular atom arrangement, so the designer can choose among 16 geometries. This experiment does not grant the freedom to change the overall diameter, bonding rules, load or mass.

The [registered plan](../configs/five-brake-design.json) uses all 120 pairs of sites.

- **Train on 1,920 random drawings.** Supply 16 examples for each pair, each with all 16 completions and the grades for all openings.
- **Test on 480 random drawings.** Give the designer four new examples for each pair. No rotated copy of any possible answer occurs in the other random questions. The [generator](../src/atompile/brake_design.py) also checks all 16 completions against the balance exclusions and the historical motion inventory through [Cold Ring](cold-ring.md). One conflict disqualifies the entire question. Reserve all patterns with at most two nonzero cuts for the next panel.
- **Test transfer to the repeating wheel.** Give the designer one question per site pair, always with 14 zeros. The 1,920 answers here contain just 1,129 distinct oriented drawings. One is the original, 48 change one tooth and 1,080 change two. Keep repeated answers available to the player but simulate each distinct wheel only once per traversal. Some rotations and prior drawings recur by design. Report this panel separately.

## Count starts and useful work together

Every completed wheel faces 16 openings, two motor types, both directions and both rolling and stationary starts. At each of these **128 starts** test the [five viscous brakes](cut-loads.md#keep-the-starts-matched) at nominal torques of 650, 787.5, 925, 1,062.5 and 1,200 pN nm. These numbers specify the drag at target speed. We measure the actual torque on the follower.

1. Require a pass on every setting for the **same** start. One failure earns zero for that start. Keep it in the denominator.
2. For each robust start sum the charged input energy, brake work and [work at uniform speed](../src/atompile/brake.py) over the five trajectories. The uniform term is the product of mean torque and net angular travel in the direction of delivery. This discounts work from speed fluctuations. Include the extra half pitch of elapsed time when the prescribed speed ramps up from rest.
3. Round each energy sum to the nearest millionth of an eV. Divide the uniform work sum by the charged supply sum, cap at one and round to the nearest millionth with ties up. Average over **all 128 starts**. The [scorer](../src/atompile/brake_scores.py) also returns the sum of eight contributions at each opening. A score combines coverage and work. It cannot by itself tell us if the gear became more efficient on the same tasks.

The main comparison is the difference in mean score between GPT-OSS-120B after self-play and the corresponding supervised player on the 480 new random drawings. Keep responses paired and resample drawings within each pair of tooth positions. Register the full learning procedure before training. Publish the orders and the proposed repeating-wheel change before making any new measurements on either evaluation panel.

## What would count as a better machine?

The learned entry is the highest-probability nonzero winning answer on the repeating panel. Break ties by smaller completed word and then earlier site pair. If the player always chooses 00, record that it kept the reference.

A separate search gets to try all two-tooth changes. Take the 24 with the most robust starts in the coarse screen, breaking ties by score and then smaller word. Re-evaluate them with the fine field at 5 and 1.25 fs. Select the one that keeps the most starts at both resolutions. Break ties by average score on that intersection and then smaller word. This method spends far more simulations than the learned entry.

File the two choices before evaluating them with direct atomic contact calculations. Require more robust starts **and** a larger ratio of total uniform work to supply on starts shared with the repeating gear at both step limits. Report torque, work and coverage separately for each entry. A better score in an interpolated field is a reason to test a drawing. Evidence of fabrication, flexibility and long-term wear would require other methods.

## How to check the screen

Use the original six [Cut Loads controls](cut-loads.md) at every load. Compare the indexed fields at half resolution with a 20 fs step limit against both full-resolution runs at 5 and 1.25 fs. For each method, count how often it accepts or rejects a start that the two direct runs judge differently. Check torque and work only on shared successes. The [runner](../src/nanollm/workshop/brake_fields.py) reverses the order of the drawings, resolutions, brake settings and launches on the second pass and checks all binary64 values.

```sh
# Check archived readings on the CPU.
python scripts/workshop/brake_fields.py check

# Rebuild once the contact and indexed fields are available.
python scripts/workshop/brake_fields.py verify --fields runs/indexed-motion
```

For a new run without the two control files, use `record` before `verify`. See [the field construction procedure](indexed-motion.md). A reverse run on the same host checks reproducibility on that host.

## Does the screen get the right starts?

Across the six previously tested wheels, **430 of 768** starts passed the direct checks. The finer estimate got the count within one while disagreeing on 41 individual starts. This is a calibration on an existing sample. It comes before drawing the new training and evaluation questions.

| Screen | Pass in both | Only in screen | Only in direct | Fail in both | Disagreements at a single load out of 3,840 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs | 407 | 41 | 23 | 297 | 236 |
| 5 and 1.25 fs | 410 | 21 | 20 | 317 | 141 |

A pass for one load in the last column requires agreement between steps within each method. The coarse screen has a single step. Here are the counts over all five loads and the resulting scores, including zeros.

| Wheel | Direct | Coarse | Fine | Direct score | Coarse score | Fine score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeating | 81 | 79 | 78 | 0.404660 | 0.390435 | 0.383059 |
| Random | 67 | 74 | 67 | 0.298757 | 0.349298 | 0.298523 |
| Earlier irregular | 69 | 73 | 69 | 0.313056 | 0.341806 | 0.312833 |
| Local pairs | 71 | 72 | 71 | 0.320586 | 0.327977 | 0.320481 |
| Single teeth | 70 | 74 | 72 | 0.316385 | 0.345436 | 0.330479 |
| First eligible local proposal | 72 | 76 | 74 | 0.330298 | 0.358748 | 0.344856 |

The coarse score even reverses the order of the random and local-pairs wheels. On shared robust starts, mean torque at each comparison step agreed to within 0.139 pN nm in the coarse screen and 0.095 pN nm in the fine one. The largest absolute difference in the uniform work fraction was 0.000228 and 0.000124 respectively. Errors in which starts pass matter far more for these six wheels.

The [control report](../reports/brake-controls.json) contains the full masks and comparisons. The [raw archive](../reports/brake-controls.json.gz) stores 11,520 launch results. Each word and step maps to a base64 block of little-endian binary64 values in brake, start and [measurement](../src/atompile/indexed_motion.py) order. Both traversals on the Spark agreed byte for byte.
