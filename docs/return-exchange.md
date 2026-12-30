# Can a mass-neutral edit fix a missed return?

One of the free rims in [Service Loads](service-loads.md) passed 23 out of 24 cycles. A negative 1,265 pN nm push on sectors 0 and 4 gave an acceptable twist. After release one atom still sat 0.223 Å from its original site. The gear reached a lower energy, which makes this a useful case for testing whether the same part can repeatedly find its starting position.

[Prepared Gears](prepared-gears.md) tries taking that first excursion before the test. Here the pair has to work from a fresh relaxation. Keep the same two gears, teeth, fixture, load sites and atom counts. Rearrange the interior of the driven gear once. The pair must weigh exactly 130,736.706 Da.

## Choose before measuring

Use the [Open Exchange](open-exchange.md) players as trained. They learned to improve the weakest stiffness gain in a spring model. Recovery after unloading is a different objective. There is only **one starting drawing** in this test. Success would give us a candidate to examine, with no estimate of how often the policy can do this on other machines.

A geometry pilot found 154 possible trades of equal length. Of these, 49 failed balance checks and 17 of the remaining 105 occurred among the available training moves in one direction or the other. Keep all 88 others. Check the carbon and hydrogen counts and reverse each edit. Save four spring estimates for each finalist. The estimates serve in the later analysis. The players receive the same kind of prompt as in training, with no information from new load cycles.

Choose six ways using the original order of the endpoint list.

* Use the base GPT-OSS-120B and the supervised, uniform-opponent and self-play designers. Use the same three-seed vote and ties as in [Flexible Exchange](flexible-exchange.md).
* Include the estimated gain and the linear predictor fitted on the Open Exchange training set.
* Repeat with reversed endpoint lists and record every seed. Freeze all six original choices before measuring any new cycle. If two players choose one drawing, it counts for both.

## A test for the designer and a second chance for the gear

First put every trade through the one cycle the original missed. Include the return. Retain invalid runs and unresolved starts as failures. Repeat in reverse order on the same Spark and compare the measurements exactly.

Use that table to nominate up to three extra designs, one at a time, excluding already chosen drawings. Among passing trades take the largest margin inside the permitted twist range, then the smallest maximum displacement on return, then the stiffest weakest opposed sector in the spring estimate. Break ties by the lower physical index. Commit these choices before running any other loads. The extra designs have seen a result from the machine and are scored separately.

Test the original choices even if they failed the first cycle. Each unique finalist faces four pairs of sectors, both signs and three torque magnitudes of 875, 1,070 and 1,265 pN nm. Use a fresh reference at each magnitude. Compare the repeated high-load cycle with its first measurement. The main question is whether the self-play choice passes **all 24**. Report both recovered and newly lost cycles. These are independent, quasistatic force-field tests. They do not establish fatigue life or torque delivered through a rotating assembly.

The [protocol](../configs/return-exchange.json) pins the original design and load records. To check a published inventory after [setup](../AGENTS.md#checks), run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/return_exchange.py check
```

For a new build use a clean output path at `reports/return-exchange-plan.json` and run `record` and `verify` instead. Verification builds the inventory again in the opposite order.

### Material held fixed

The [inventory](../reports/return-exchange-plan.json) contains 28 chain endpoints and 88 distinct resulting drawings. Each retains 7,310 carbons, 3,584 hydrogens and 12,828 carbon–carbon bonds in the follower. Its weakest opposed-sector spring stiffness ranges from 278.327 to 279.418 Å² over these choices. The two builds on the Spark reproduced every carbon index and all 352 rounded spring estimates.

## Recreate the nominations

Use [the same weights and tokenizer](open-exchange.md) as in the original experiment. Leave the initial choices file at its published path to supply the fitted linear coefficients. In a fresh run set `EXCHANGE` to the directory containing `models/fit.json` and set `CHECKPOINTS` to the local checkpoint directory. The two commands for inference load the original model independently and reverse the order of the two requests. They compare the complete record including the unrounded scores and hashes of the cached model states.

```sh
plan=$(sha256sum reports/return-exchange-plan.json | cut -d' ' -f1)
job=scripts/workshop/return_players.py
for mode in record repeat
do
    python "$job" "$mode" --plan "$plan" --root "$EXCHANGE" --checkpoints "$CHECKPOINTS"
done
python "$job" check --plan "$plan"
```

The last command alone reconstructs the vote from the recorded scores on CPU. It requires no model files. The entire prompt depends on the parent and the endpoint list. The spring estimates for children enter only the later choice among successful candidates.

## Repeat the force tests

Use the pinned [LAMMPS build and potential](bevel-flex.md#reproduce-the-comparison). Set `LIBRARY` to the shared library and use a fresh `RUN` folder. Each drawing has an individual directory containing coordinates and forces after the initial relaxation, after the push and after release. Missing records due to a failed solve remain in the counts.

```sh
picks=$(sha256sum reports/return-exchange-choices.json | cut -d' ' -f1)
trial() {
    python scripts/workshop/return_trials.py "$@" --root "$RUN" --picks "$picks" --library "$LIBRARY"
}
for mode in measure repeat record verify
do
    trial screen "$mode"
done
```

For concurrent jobs, divide the single-cycle stage into disjoint half-open ranges with `--start` and `--end`. Repeat each range in reverse order. Run `record` after every range has completed. After committing that report and the shortlist, run

```sh
shortlist=$(sha256sum reports/return-exchange-screen.json | cut -d' ' -f1)
for level in high middle low
do
    for mode in measure repeat
    do
        trial final "$mode" --screen "$shortlist" --level "$level"
    done
done
trial final record --screen "$shortlist"
trial final verify --screen "$shortlist"
```

Use `check` on the published reports to regrade the archived measurements without invoking the force solver. The two `record` steps above require fresh output paths. To compare fresh runs against existing reports, use `verify` alone after each pair of measurements. The complete test also compares the original and repeated zero, push and release of the critical cycle against the initial screening record.

## Which edits did the models choose?

The [submitted choices](../reports/return-exchange-choices.json) gave four distinct repairs. All three fitted methods nominated option **63**, moving eight carbon sites at fixed composition. Two self-play seeds picked it independently. The other trained methods each had a three-way tie and selected it on summed scores. Testing this edit once per pass will check all three nominations, but will not distinguish those three training methods.

| Method | Original order, used in service | Reversed, diagnostic only |
| --- | ---: | ---: |
| GPT-OSS base | 6 | 41 |
| Supervised | 63 | 64 |
| Uniform opponent | 63 | 58 |
| Self-play | 63 | 58 |
| Estimated gain | 51 | 51 |
| Linear control | 55 | 55 |

Indices start at zero in the physical pair list. Inverting the request order in a separate Spark process recovered all 624 saved scores and both prefix hashes exactly. Reversing the **list** within the request changed all four model nominations. The two engineering controls use the physical inventory directly.

## One push, then release

In [two matching runs](../reports/return-exchange-screen.json), **49 of 88** same-mass edits passed the cycle the parent missed. Another 21 reached the requested twist but failed to return. All 70 resolved cases were inside the twist band. The spring estimate alone cannot tell us whether a drawing returns.

The base model's choice (6) and both engineering choices (51 and 55) passed. The three trained methods chose 63. It relaxed at zero load, then the coordinate check stopped the force calculation during the push. We have **no valid loaded state** for that drawing and count the attempt against each method. This is insufficient evidence to say that the actual gear would break. In total, six calculations stopped at zero, eleven during the push, and one other result was unresolved. The [state summaries](../reports/return-exchange-screen.json.gz) preserve the failed solves.

When the endpoint list was reversed, the uniform-opponent and self-play choices (both 58) passed. That was a diagnostic. The choice used for scoring stays at 63.

### Shortlist frozen before the other cycles

Keep 6, 51, 55 and 63. Add 11, with 3.81846 millidegrees of twist margin, 68, with a maximum residual of 1.71 × 10⁻⁷ Å after release, and 54, with the greatest remaining minimum spring stiffness among passes. Only the latter three benefited from the screen. The [distance study](rim-patch.md) asks a separate question about where the material changed.

## Did the first choice fix all 24 cycles?

**The self-play choice missed two cycles.** Supervision, the uniform opponent and self-play chose the same edit. Move 63 passed 22 cycles. Its negative push on sectors 0 and 4 was unresolved at 1,070 pN nm, and the solve stopped at 1,265 pN nm. That leaves the original failure unresolved and costs a second pass. Both count as failures under the agreed rule. Neither establishes a fracture.

**Six other edits passed all 24 cycles** on a fresh relaxation without a preparation pulse. Three were nominated before any measurements and three were selected using the single-cycle results. The first three show that the physical improvement was available without any feedback. The unmodified model and both engineering rules found it on this drawing. This comparison tests the transfer of a stiffness policy to recovery after unloading.

| How the edit was selected | Move | Passed | Smallest clearance from either twist limit, millidegrees |
| --- | ---: | ---: | ---: |
| Unmodified GPT-OSS | 6 | 24/24 | 0.2352 |
| Estimated net gain | 51 | 24/24 | 0.2706 |
| Linear predictor | 55 | 24/24 | 0.2665 |
| All three trained methods | 63 | 22/24 | Unresolved |
| Screened for twist margin | 11 | 24/24 | 0.2608 |
| Screened for return distance | 68 | 24/24 | 0.2572 |
| Screened for minimum spring stiffness | 54 | 24/24 | 0.2238 |

All [168 tests](../reports/return-exchange.json) were repeated on the Spark. See [the individual states and failures](../reports/return-exchange.json.gz). The [sequence study](load-sequences.md) asks what changes when trials share a history. The [four additional repairs](steady-patch.md#did-the-repairs-hold-at-other-loads) came from inspecting the screening results. Keep them separate from the original choices.
