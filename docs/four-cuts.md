# Can we remove four chains and keep the gear working?

[Move 42](trim-exchange.md#can-the-trained-designers-repair-either-trim) was the lightest trim that passed every static test at 1,070 pN nm. The pair weighs **122,294.479 Da**. Its worst twist was already 39.704 millidegrees, close to the limit of 40. We want a machine below **122,000 Da** that can still take the same load and return to its starting shape.

Try the [interactive cutting experiment](gallery-cuts.md). Restore or remove a chain, compare the estimates with the loaded wheels and export an edited drawing.

## Change the inside of the wheel

The [original gear](../reports/trim-exchange.json) has 20 removable chains. Each path connects two ends at the surface of an opening. Keep the teeth, shafts, hub and driver unchanged. Pick all the paths at once. They cannot share a carbon or a bond between them. Rebuild the full geometry with hydrogen caps and check its chemistry, clearance and balance.

Each path removes its carbon atoms and a net two hydrogens. **Removing 24 carbons in three pieces would miss the target by just 0.167 Da.** Removing the same number in four pieces saves two more hydrogens and crosses the threshold.

| Paths | Carbon atoms | Sets before contact check | Non-touching sets | Pair mass, Da |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 11 | 11 | 122,196.375 |
| 2 | 16 | 55 | 55 | 122,098.271 |
| 3 | 24 | 165 | 165 | 122,000.167 |
| 4 | 24 | 282 | 222 | **121,998.151** |

We counted these paths before setting the [protocol](../configs/four-cuts.json). These are counts before rebuilding the candidate wheels. Keep a reason for each rejection. Rank all eligible sets at each mass independently. A winner may use a completely different set of cuts from the next heavier winner.

## Ask the same model a new question

The [bounded GPT-OSS-120B designers](bounded-chains.md) learned to move material. Here we use only their **removal** scores. The original prompt, token positions, A and B logits and adapter weights stay fixed. Each endpoint has its own context. A marker tells the model the action, length, location and a rounded estimate of how much strain energy the cut removes. Two paths can have the same marker. The legal combinations always use their physical identities.

* **Prior** uses the negative inverse hyperbolic sine of the estimated loss divided by 2,000 parts per million. Recover the estimate from the marker as in the original task.
* **Self-play, supervision and uniform opponent** add the learned correction to the prior. For each path compute the change in the A minus B logit contrast in float32. Add `0.25 × tanh(change / 4)` to the prior in float64. Average across the three training seeds within each method.
* **Base** uses the unmodified model’s A minus B contrast. **Unrounded** uses the negative loss in parts per million before rounding or binning. Both see one chain at a time.
* **Spring search** sees the whole new shape. Solve for its stiffness on each diameter. Multiply the parent’s measured angle in each signed direction by the ratio of old to new stiffness for that diameter. Maximize the smallest predicted margin to either twist limit in millidegrees. Put unresolved solves last, keeping such drawings available to all methods.

Sum path scores within a set for every method except spring search. Round each final score to the nearest 10⁻⁸, with ties to even. Take the highest and break ties by the lowest ordered tuple of path numbers. Number paths from zero by sorted carbon indices. Each method gets one nomination per mass. We will publish predictions in both traversal orders before looking at new force measurements.

## What will count as a win?

The primary target is **eight passing load and release tests for the four-cut self-play nomination**. Separately report whether any method found a qualifying gear below 122,000 Da and the lightest passing nomination at any mass. Never substitute one method’s success for another’s. If a method has no eligible set at a mass, it cannot succeed there.

Run the [same AIREBO test](trim-service.md#two-different-tests) with four diameters and both load signs. Use the original fixed hub, torque, motion limits and unloading conditions. Keep all failed and unresolved trials. Repeat with drawing, diameter and sign order reversed. Compare the state hashes as well as the outcomes.

These are related changes to a single known wheel. The model has seen similar endpoints. Its score for a path cannot change in the presence of a second cut. The tests give a comparison of proposed machines under static load. A passing machine would still need to demonstrate motion.

## Which wheels stayed balanced?

Only **83 of the 222** four-cut wheels passed the geometry checks. The other 139 shifted the center of mass by more than the 0.05 Å limit. Across all four groups, imbalance accounted for all 246 rejections. Every remaining spring system had a solution.

| Paths | Eligible wheels | Rejected | Best predicted peak twist, millidegrees |
| ---: | ---: | ---: | ---: |
| 1 | 6 | 5 | 40.156 |
| 2 | 38 | 17 | 40.628 |
| 3 | 80 | 85 | 41.282 |
| 4 | 83 | 139 | 41.238 |

The [candidate list](../reports/four-cuts-list.json) contains the 20 markers, 453 sets of paths and the four elastic constants of each eligible wheel. Reversing the order reproduced the list exactly. The calibrated spring search predicts that **none** of the 207 wheels will stay within the limit of 40 millidegrees. The prediction leaves all 207 eligible for nomination. The measured force test decides whether a wheel passes.

## Which cuts did the models make?

**All nine trained designers made the same four choices as the prior.** They preserved that order at the top even though each adapter changed some marker scores. The raw estimate without rounding and binning made a different choice in the lightest group. A success for that group’s self-play nominee would also be a success for the prior.

| Paths | Self-play, supervision, uniform and prior | Base | Unrounded loss | Spring search |
| ---: | --- | --- | --- | --- |
| 1 | 15 | 15 | 15 | 15 |
| 2 | 15, 16 | 13, 15 | 15, 16 | 0, 15 |
| 3 | 8, 15, 16 | 8, 13, 15 | 8, 15, 16 | 0, 3, 15 |
| 4 | 9, 10, 15, 19 | 4, 7, 14, 15 | 4, 10, 15, 16 | 4, 10, 13, 15 |

Every nomination includes path 15, the eight carbons numbered 1858, 1859, 1865, 1869, 1877, 1878, 1882 and 1887 in the original drawing. The [full record](../reports/four-cuts-choices.json) contains the votes of each seed and the two letter logits behind each score. The 28 selections leave **11 distinct wheels** for the signed load tests. Both GPU traversals produced the same hidden states by digest and the same 400 logits.

## Did any nominated wheel qualify?

**No.** The four-cut self-play wheel made the weight target but passed **six of eight** signed loads. Both misses were on diameter 2–6. It twisted **40.306** and **40.296 millidegrees** there. Every direction returned after release. The fitted spring estimate put its worst twist at 41.551 millidegrees.

At exactly the same mass the spring search also passed six tests and returned eight times. It predicted a lower peak of 41.238 but measured a higher peak of **40.593**. The self-play choice came closer to passing than the spring choice in this static calculation. Its prior, supervised and uniform-opponent counterparts chose the same gear.

| Chains removed | Pair mass, Da | Passes of 8 | Credited returns | Largest resolved twist, millidegrees |
| --- | ---: | ---: | ---: | ---: |
| 15 | 122,196.375 | 7 | 7 | 39.816 † |
| 0, 15 | 122,098.271 | 6 | 8 | 40.201 |
| 13, 15 | 122,098.271 | 3 | 4 | 55.310 |
| 15, 16 | 122,098.271 | 6 | 8 | 40.269 |
| 0, 3, 15 | 122,000.167 | 6 | 8 | 40.737 |
| 8, 13, 15 | 122,000.167 | 6 | 8 | 40.671 |
| 8, 15, 16 | 122,000.167 | 6 | 8 | 40.748 |
| 4, 7, 14, 15 | 121,998.151 | 4 | 6 | 56.979 ‡ |
| 4, 10, 13, 15 | 121,998.151 | 6 | 8 | 40.593 |
| 4, 10, 15, 16 | 121,998.151 | 6 | 8 | 40.718 |
| 9, 10, 15, 19 | 121,998.151 | 6 | 8 | 40.306 |

† One positive 3–7 load on the single cut did not resolve. Refinement stopped on bad local curvature with a force norm of 0.001966 eV/Å. Its release resolved, but the loading point did not qualify for a credited return. The seven valid twists stayed in range. The calculation left the eighth twist unconfirmed.

‡ The positive 2–6 load for the four-cut base choice stopped on a displacement or coordinate guard. There is no valid twist or release from that attempt. The table retains both incomplete trials in the denominator.

In total **62 of 88** tests passed, 81 earned a return and 86 supplied a valid loaded twist. Reversing the order on the same Spark reproduced the complete [records](../reports/four-cuts.json.gz), including all 185 saved states. The [aggregated scores](../reports/four-cuts.json) preserve the code and input digests. These 11 nominations leave 196 eligible choices open. The [full comparison](all-cuts.md) keeps the original nominations fixed.

[Can we do better by putting carbon back?](restored-paths.md) Remove five chains and restore a sixth at the same mass. Try 34,319 placements before balance and geometry checks.

[How much torque can each of the four lightest drawings take?](tested-torque.md) Keep the mass constant and change the load. The follow-up checks eight torque levels with the same hub, signs and twist limits.

## Rebuild the list

Use a checkout with the [published six-carbon repair](../reports/trim-exchange.json) and the [CPU environment](../AGENTS.md#checks). Start with the same unmodified parts. The full spring comparison needs NumPy and SciPy. It needs neither a GPU nor new force measurements.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
select_cuts=scripts/workshop/four_cuts.py
python "$select_cuts" control
python "$select_cuts" verify
```

When creating a new list, use `record` before `verify`. The two commands visit all candidate sets in opposite orders. With a verified checkout, use `check --plan "$PLAN"` to check just the enumeration, digests and ranking inputs. Set `PLAN` to the SHA-256 of `reports/four-cuts-list.json`.

The [inventory](../src/nanollm/workshop/four_cuts.py) numbers the paths before checking for contacts. Removing `c` carbons in `p` pieces must reduce the hydrogen count by `2p` and the number of carbon bonds by `2c − p`. The [selection code](../src/atompile/four_cuts.py) checks the expected mass and set count independently for each group. The four elastic constants use the original diameter order 04, 15, 26 and 37.

## Reproduce model nominations

Use the [CUDA environment](../AGENTS.md#checks), set `CK` to the local checkpoint root and set `VOTES` to a fresh directory. The [published adapters](https://huggingface.co/nicktitterton/nanollm/tree/bounded-players) must match the manifest in the protocol. Keep the default model folder or pass `--folder` with the downloaded directory. This uses GPT-OSS-120B revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`.

```sh
python scripts/download_experiments.py bounded-players --out artifacts/experiments
cut_player=scripts/workshop/cut_deletions.py
for mode in control first repeat verify
do
    python "$cut_player" "$mode" --plan "$PLAN" --checkpoints "$CK" --root "$VOTES"
done
```

Use `record` just before `verify` to create a missing report. Use `check --choices "$PICKS"` to repeat the selection without a GPU, with the digest of the recorded choices in `PICKS`.

The [GPU runner](../src/nanollm/workshop/cut_deletions.py) presents each 136-token input at batch size one. It reads the base logits before loading any adapter. It changes the order of the inputs and the adapters in the second process and restores the physical order before comparison. The [reader](../src/atompile/cut_deletions.py) reconstructs scores for each seed, resolves shared choices and sends only the seven registered methods per mass to the load tests.

## Repeat the signed tests

Use the [pinned LAMMPS library and CH potential](bevel-flex.md#reproduce-the-comparison) and the [same service test](trim-service.md) as the parent. Set `LIBRARY` to the path of the shared library, `WORK` to a fresh directory and `PICKS` to the SHA-256 of `reports/four-cuts-choices.json`.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
forces=scripts/workshop/cut_load_test.py
python "$forces" control --library "$LIBRARY" --root "$WORK"
for mode in inputs measure repeat verify
do
    python "$forces" "$mode" --root "$WORK" --choices "$PICKS" --workers 2 --library "$LIBRARY"
done
python "$forces" check --choices "$PICKS"
```

Use `record` before `verify` to create a new report. The [runner](../scripts/workshop/cut_load_test.py) checks the state digests while intermediate coordinates and forces are in a temporary directory. It saves the digests and the measured responses. The [reader](../src/atompile/cut_load_test.py) checks the full ballot against the physical results.

Before running the eleven distinct nominations, we matched all **17** published states of Move 42 on the Spark. Those include the unloaded reference and a load and release for each sign of four diameters. The input check also recovered the expected masses and unchanged outer teeth for each nomination.
