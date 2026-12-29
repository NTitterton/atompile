# Can a gear that bends too far be repaired at the same mass?

[Two lightweight pairs](lighter-gears.md#how-light-was-the-best-passing-pair) passed the recovery checks but missed the deflection limit at all four signed loads. Both weigh less than the lightest confirmed pass. **Regrow** lets a designer move material through the body of one of these gears 36 times. Can either shape meet its original requirements without getting any heavier?

| Starting gear | Pair, Da | Deflection range, mdeg | Mass below lightest pass, Da |
| --- | ---: | ---: | ---: |
| 240317-refresh-434 | 113,514.414 | 41.650–41.687 | 1,639.714 |
| 240318-once-411 | 113,986.875 | 45.291–45.410 | 1,167.253 |

The [load and release exercise](compliance.md#the-design-brief) requires 20–40 millidegrees at ±1,000 pN nm, small residual motion, intact bonds and a resolved numerical solution. Use the **original** ±0.5° search limit. Keep the starting shapes, support and load definitions fixed. An unresolved result does not earn a pass.

## What can evolve?

The starting points have different histories. The first had its energy map updated as material was removed. The second came from a fixed map. Either can now fill a hole, thicken a thin connection or branch in a different direction by [moving a short chain of carbons](material-swaps.md#which-moves-go-first). The edits preserve the exact carbon, hydrogen and carbon bond counts, balance tolerance, shaft, rim, working teeth and driver. Chemistry and geometry checks remain in force.

1. Generate a [Sectors menu](sectors.md#what-can-the-model-change) for the current shape. Use the same deterministic mixture of three highly ranked and three sampled options with shuffled letters. Exclude training drawings, exact training exchanges in either direction and drawings already evaluated on this path, including its start.
2. Ask the designer which letter to try. A model sees the whole-rim estimate and the six numerical descriptions. It gets no previous answers and cannot request a force calculation. The shape it keeps determines which edits become possible next.
3. Measure the selected edit with the [whole-rim spring model](body-response.md#what-the-score-means). Keep a strict increase in stiffness. Otherwise retain the parent and omit the attempted drawing from subsequent menus. A failed solve consumes an attempt. Stop at 36 attempts or when a complete menu cannot be built.
4. Commit every final shape and the full search history. Measure the [two physical load cycles](lighter-gears.md#which-shape-wins) on each distinct finalist twice on the same Spark, using AIREBO. Check all saved states and report all outcomes. Never use the force-field results to choose between attempts.

## Which methods get the same budget?

Use frozen [GPT-OSS-120B Sectors players](sectors.md#what-did-the-players-learn-on-the-ellipse-drawings). Compare the base model, supervision, reward training with a uniform tester, and self-play. All three fitted seeds enter each learned method. The Sectors tester has no control over the two prescribed load cycles. It originally learned to challenge individual sectors. Repeated edits followed by a twist of the **whole** rim are a transfer test.

Include the first shuffled letter, the largest estimated gain, the largest estimated gain minus loss and the original ridge regression. One more search evaluates all six letters on a common parent and keeps the best strict improvement. This last method gets six menus instead of 36. Each method has the same 36 new candidate solves and one submitted design per starting gear. Menu construction also uses a spring solve on the parent. Count that cost separately. Identical prompts or drawings may share calculations but still count against each player's allowance.

The [primary comparison](../configs/regrow.json) is the self-play pass fraction minus the supervised pass fraction. Give each of the two parents and each training seed equal weight. The two failures were chosen deliberately. The six choices per trained method cannot support a population estimate across gear families.

## What was already known?

We designed this test after the original load measurements, the [material exchange study](material-swaps.md#did-the-spring-winner-pass-the-atomistic-test), the Sectors training results and a count of [carbon routes](bond-routes.md). We had checked the menu sizes on six lightweight designs. The two chosen bodies had 456 and 432 candidate exchanges before filtering. Their best displayed initial net estimates were very different, 26,727 and 36 parts per million respectively. No new candidate stiffnesses were needed to make that check. We fixed this plan before grading the original Sectors evaluation.

## How much can the first move change?

The [starting record](../reports/regrow-start.json) fixes every carbon index, all six legal exchanges on each gear and the original numerical coefficients. The generator excluded 6,971 training drawings and 4,588 training exchanges in either direction. The listed numbers are **estimates** in parts per million. None use a child solve.

| Parent | Whole-rim spring score, Å² | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 434 | 264.5900778 | 26,727 | 24,926 | 10,758 | −630 | 16,494 | 898 |
| 411 | 248.2578023 | 36 | −214 | −1,091 | 0 | 25 | 11 |

Both designs bent too far. The discrepancy between their menus matters because improving the current shape can expose new chains. A low initial estimate need not preclude a larger improvement after more exchanges.

The opening assumes the [original sources and exclusions](../src/nanollm/workshop/regrow.py). Recreate it with the following command.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/workshop/regrow_start.py --verify
```

The [referee](../src/atompile/regrow.py) checks that the original drawing never returns, a rejected drawing cannot be tried twice, all six choices in a batch count against its allowance and the tester cannot override the designer. Each outcome keeps the whole menu, selected letters, measured stiffnesses or numerical errors and the letter retained, if any.
