# Can GPT-OSS improve the lightest trims?

Start with the [two paths of surface cuts](trim-service.md). Cut 34 is the first lighter than the regular 90% drawing. Cut 39 weighs less than 122,000 Da. Both start below the intended budget. Both exceed the allowed twist in at least one spring forecast. This follow-up asks whether the [Single Chains](single-chains.md) designers can make a useful change on an actual flexible gear.

The [protocol](../configs/trim-exchange.json) precedes inspection of the new parent forces and the held-out Single Chains grades. All tested interiors come from a single gear family. This is a transfer example. Success on two related drawings cannot estimate a general win rate.

## One exchange per method

Each move cuts a chain of two to ten carbon sites and replaces a gap of the same length elsewhere. Check the new caps, the body balance, connectedness, chemistry, total mass and reverse edit. Use the same teeth and the unaltered driver. Each method sees exactly the same legal exchanges on a given parent.

| Drawing | Pair mass, Da | Potential exchanges | Pairs also available during training |
| --- | ---: | ---: | ---: |
| Step 34 | 122,294.479 | 389 | 129 |
| Step 39 | 121,972.113 | 357 | 129 |

Exclude every pair that was possible on the 996 training drawings, even if the old action was later rejected. Match both directions. No training drawing has either pair mass and the training edits conserve mass. The two parents may share edits and have familiar individual endpoint labels.

* **Self-play** uses the guided designer and the three fixed training seeds. Each scores an individual carbon chain from its location, length and estimated contribution. Sum the endpoint scores for each legal exchange. Take the move with most seed nominations, then the highest sum of scores across all seeds among tied nominees. Resolve any last tie in physical order.
* **Uniform opponent** uses the same rule with the three designers trained against a uniform distribution over sectors.
* **Fixed prior** uses just the binned estimate that gave both learned policies their starting preference.
* **Net estimate** maximizes the difference in estimated strength between the restored and removed chain, in integer parts per million.
* **Full spring search** can afford four new spring solutions per child. It chooses the largest predicted minimum distance to either twist limit across the eight signed tests at 1,070 pN nm. This expensive control has more information than the other methods.

Keep the unchanged gear as a separate control. The main question is whether the self-play nominee passes **all eight** independent static tests and returns after each one. Compare it directly to its own starting shape and to the net estimate. Score all other nominees and keep overlaps visible. No preconditioning. Use the same AIREBO solver, twist and release limits, opposite traversal and full failure accounting as [the original window](trim-service.md#two-different-tests).

## Rebuild both inventories

Run `python scripts/workshop/trim_exchange.py record --reserve-gb 750 --workers 3` in a fresh checkout without the output file. Use `verify` for an independent reconstruction and `check` for the checks that use the saved geometry and forecasts. Keep the same CPU numerical libraries across hosts for bitwise verification. Only the static tests can establish whether the selected edits actually meet the twist and release requirements.

## Which legal edits look plausible?

Both passes through the [inventory](../reports/trim-exchange-plan.json) found the same 247 distinct changes. The two trained policies will see 84 individual descriptions, one per chain. Only the spring search can use the last two columns below.

| Cut | Excluded during training check | Failed balance | Legal | Chains | Forecast passes | Best twist margin, millidegrees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 34 | 129 | 93 | 167 | 50 | 3 | +0.2433 |
| 39 | 129 | 148 | 80 | 34 | 0 | −1.7494 |

All 247 spring solutions resolved. A positive margin means the estimated loaded twist falls inside the allowed range across all eight loads. The calculation does not predict whether the wheel will return after release. The smaller gear looks especially difficult even for an exhaustive spring search.

## Run the trained designers

Use the same checkpoint directory and trained models as in [Single Chains](single-chains.md). Pass a fresh private directory as `RUN`. Each of the two Spark processes independently reads the base weights, runs all 84 contexts for all 136 tokens, and evaluates the 24 adapters. The first 35 blocks process batches of eight. The last block reads 32 instances at a time.

```sh
script=scripts/workshop/trim_policies.py
PLAN=f600ecf4ed34fc396be7196b477521fb068d3beded266f5b68d917495e85906e
for step in first repeat
do
    python "$script" "$step" --root "$RUN" --plan "$PLAN" \
        --models "$MODELS" --checkpoints "$CHECKPOINTS"
done
python "$script" verify --root "$RUN" --plan "$PLAN" --checkpoints "$CHECKPOINTS"
```

Run `record` before `verify` to create a missing report. The independent token receipt has SHA-256 `f126299ef84dee4d1bcf6564fa69d2ccc829c0485a01ef41dfa817371141bf92` over the canonical list of lists of token IDs. The [checker](../src/nanollm/workshop/trim_policies.py) requires agreement on those inputs, the digest of the frozen hidden states and each raw score. It repeats the vote after restoring the physical order and only then adds the engineering comparisons.

## Compare against the original wheels

A tie between policies on the same wheel uses one simulation and one vote record per policy. The [grading code](../src/atompile/trim_transfer.py) checks all five decisions even if they agree. Rebuild every candidate from the original carbon indices before running the solver. The common exterior, formula, mass, driver, size and mounting must remain unchanged. The code compares all four elastic constants with the originals from the transfer inventory. None of the 247 calculations needed the fallback for an unrestrained spring.

Use the [same simulator](trim-service.md) as the parent sweep. Set `PICKS` to the SHA-256 digest of `reports/trim-exchange-choices.json`, `PARENTS` to the digest of `reports/trim-loads.json` and `WORK` to a fresh folder. The two passes need the original inventory and the nominations. They use no parent results.

```sh
script=scripts/workshop/trim_transfer.py
for step in measure repeat
do
    python "$script" "$step" --picks "$PICKS" --library "$LIBRARY" --root "$WORK" --workers 3
done
python "$script" verify --picks "$PICKS" --root "$WORK" --parent-report "$PARENTS"
python "$script" check --picks "$PICKS" --parent-report "$PARENTS"
```

Use `record` before `verify` to create missing reports. The second pass reverses the submission order and the order of both the axes and the signs. Check the original atom coordinates and forces for every zero, loaded equilibrium and release. A repair needs a passing starting point under no load, eight compliant responses and eight returns after unloading on a wheel that did not already pass. All failures count.

## What each method chose

The two GPT-OSS runs gave identical scores for every endpoint. Both trained methods chose the same transfer on each wheel. Five of six individual designers picked move 60 on step 39 despite a negative estimate. The third self-play designer chose 35.

| Wheel | Move | Nominated by | Estimated net gain, ppm | Predicted twist margin, millidegrees |
| --- | ---: | --- | ---: | ---: |
| 34 | 42 | Fixed prior and raw estimate | 93,996 | +0.086 |
| 34 | 123 | Self-play and uniform opponent | 22,927 | −0.663 |
| 34 | 163 | Full spring calculation | 91,976 | +0.243 |
| 39 | 29 | Full spring calculation | 22,171 | −1.749 |
| 39 | 40 | Raw estimate | 22,913 | −2.306 |
| 39 | 60 | Self-play and uniform opponent | −3,363 | −2.120 |
| 39 | 64 | Fixed prior | 20,624 | −1.918 |

The [complete ballot](../reports/trim-exchange-choices.json) fixes the seven distinct drawings before the first AIREBO run on the proposed changes. Only two have a positive predicted margin. The window in the spring calculation is a forecast. The physical comparison also requires recovery after unloading.

## Can the trained designers repair either trim?

**Neither trained policy repaired a gear.** At step 34 their shared choice recovered 37+ but still twisted too far in both directions on diameter 26. At step 39 it lost 37+ and gained no other direction. Both results include every nominated move from the [locked votes](../reports/trim-exchange-choices.json).

Only **move 42 at step 34** passed all eight pushes and releases. The two simplest methods chose it. It saves 33.677 Da against the regular Ring 90 drawing, which failed all eight tests, and 122.126 Da against [step 33](trim-service.md#which-cuts-passed-at-1070-pn-nm), which passed all eight. The margin on peak twist was 0.296 millidegrees.

| Cut and move | Proposed by | Passed of eight | Valid returns | Peak resolved twist, millidegrees |
| --- | --- | ---: | ---: | ---: |
| 34 unchanged | Control | 5 | 7 | 55.569 |
| 34 → 42 | Fixed prior and net estimate | 8 | 8 | 39.704 |
| 34 → 123 | Both trained methods | 6 | 8 | 40.198 |
| 34 → 163 | Full spring search | 6 | 7 | 40.032 |
| 39 unchanged | Control | 6 | 8 | 41.147 |
| 39 → 29 | Full spring search | 6 | 8 | 41.186 |
| 39 → 40 | Net estimate | 5 | 8 | 41.494 |
| 39 → 60 | Both trained methods | 5 | 8 | 41.203 |
| 39 → 64 | Fixed prior | 5 | 8 | 41.219 |

Moves 42 and 163 both restore the six sites 1562, 1563, 1565, 1566, 1573 and 1575. The difference is where they remove six carbons. Move 42 removes 1008, 1009, 1020, 1276, 1277 and 1279. Move 163 removes 2856, 2857, 2862, 2866, 2867 and 2871. The full spring search preferred 163. The force calculation found too much twist on 26+ and an unresolved loaded state on 37+. Even though the unloading solver finished, that unresolved trial earns no return credit.

The [complete record](../reports/trim-exchange.json) covers 56 signed measurements, each repeated in reverse traversal. Its top-level `decision.passed` and `decision.repaired` count self-play outcomes. The per-method comparisons retain the success of the other methods. Only seven of the 247 possible exchanges had a force calculation. These tests say nothing about rotation or endurance.
