# Does the useful cut move with the contact?

Two [earlier repairs](common-gains.md) switched tooth 9 from cut 1 to cut 0. That fixed the same close encounter when reversing from rest, with only about 0.00046 in clearance ratio to spare. Both drawings also had cut 2 at tooth 1. If the benefit depends on where these teeth meet the driver, turning the follower halfway around should change which edit works.

## The test

Take the [first new drawing](../reports/opposite-teeth-plan.json), `3X0223023Y300212`. Only tooth 1 (X) and tooth 9 (Y) can change. Tooth numbers start at zero. Each complete pair has a moving mass of 115,570.736 Da.

| X Y | Follower | Change from 11 |
| --- | --- | --- |
| 11 | `3102230231300212` | Keep both |
| 10 | `3102230230300212` | Change tooth 9 |
| 01 | `3002230231300212` | Change tooth 1 |
| 00 | `3002230230300212` | Change both |

**One drawing earns one success** if the two single edits switch places as follows at the 925 pN nm brake setting. Each cell must agree at 5 and 1.25 fs.

| Opening | Driver tooth | Follower register | Change 9 only | Change 1 only |
| --- | ---: | ---: | --- | --- |
| 0 | 0 | 5 | Pass | Fail |
| 8 | 0 | 13 | Fail | Pass |

Keep both-pass, both-fail, opposite, one-sided and grid-dependent outcomes in the denominator. The [rule](../configs/opposite-teeth.json) asks whether this happens for a majority, at least 33 of 64 new backgrounds. This is a descriptive count on a particular set of wheels. Both single edits could work equally well and score zero by this rule. We also count gains and losses against 11 and keep the result of editing both teeth.

The 64 drawings come from a fixed random seed. Start with the 278,078 earlier rotation classes and 17,619 excluded balance cases used in [Five Brakes](five-brake-design.md). Add every planned drawing from all three of its panels and every wheel from Common Gains, bringing the history to 316,497 rotation classes. Require all 16 possible cut pairs for each new drawing to pass the balance screen and be distinct after rotation, even the twelve we never launch. One proposal collided with history and was discarded. These exclusions cover the specified search history, without claiming novelty across other sources.

The four earlier wheels (before and after on drafts 244 and 1,739) are separate controls. Their codes are 21 and 20. At the original brake setting, all 16 historical measurements must reproduce exactly at the two openings and integration grids.

## What changes in a trial?

Start the driver from rest in reverse at a fixed 81.5 Å spacing and −5.75 Å axial offset. Run a half-pitch ramp and 16 pitches, 42 ps each. Keep the [Five Loads](five-loads.md) requirements including the 80 eV supply limit and the 0.68 minimum separation divided by contact length. Run each start again at ±0.1% and ±0.5% of the original brake rating. A stricter secondary count requires the predicted switch for the **same drawing** at all five settings.

Record the closest approach in each seated run and find the nearest pair by species from the two rotor angles. The follower index in the combined atom list includes the driver atoms. The optional tooth number identifies atoms in the variable part of the tooth decomposition. An atom shared by every cut can still lie at the tip of a tooth. The nearest pair is a diagnostic and cannot by itself establish causation. The rigid model omits heat, flexure and fabrication error.

## No switch in 64 drawings

**None of the 64 backgrounds showed the predicted switch.** At opening 8 every choice already passed. At opening 0 the edit at tooth 9 rescued 14 of the 30 failing backgrounds at 925 pN nm. Editing tooth 1 alone changed no grades. Neither step size changed a grade on any of these comparisons.

| Brake rating in pN nm | At opening 0 both single edits passed | Only the tooth 9 edit passed | Both failed | At opening 8 both passed |
| ---: | ---: | ---: | ---: | ---: |
| 920.375 | 34 | 14 | 16 | 64 |
| 924.075 | 34 | 14 | 16 | 64 |
| 925 | 34 | 14 | 16 | 64 |
| 925.925 | 34 | 4 | 26 | 64 |
| 929.625 | 34 | 0 | 30 | 64 |

The same 14 backgrounds benefited at the first three loads. For them, after the edit the minimum separation ratio at 925 ranged from 0.680462 to 0.680838 across both steps. Raising the brake by 0.1% put ten of the 14 below the 0.68 floor. Only backgrounds 14, 30, 38 and 43 still benefited, using zero-based positions in the [drawing list](../reports/opposite-teeth-plan.json). A 0.5% increase removed every gain.

The closest encounter also moved. Across all 2,560 new launches at opening 0 the nearest follower atom belonged to the variable part of tooth 9 in 1,200 cases and tooth 10 in 1,288. At opening 8, 2,158 of 2,560 nearest follower atoms were shared across all cuts. None belonged to the variable part of tooth 1. At the nominal load every opening 8 clearance ratio was at least 0.69247.

### A pattern in the neighboring cuts

At opening 0, tooth 10 separated the 16 backgrounds where neither single edit worked (cut 0), the 14 where editing tooth 9 helped (cut 1), and the 34 that already passed (cuts 2 and 3). In the middle group at +0.1%, every surviving repair had cut 2 at tooth 8. The following rule reconstructs all 5,120 launch grades on the 64 backgrounds, including the unchanged and double edits.

- At opening 8 predict a pass.
- At opening 0 predict a pass for cuts 2 and 3 at tooth 10. Predict a failure for cut 0 there.
- For cut 1 at tooth 10 require cut 0 at tooth 9. Then allow the first three brake settings, and allow 925.925 only with cut 2 at tooth 8.

This is a retrospective observation. Tooth 10 happened to take one value per background, so the data cannot separate the effect of that cut from the other 13 fixed positions. The same limitation applies to tooth 8. Varying all three neighbors within each new background can test the explanation.

[Read the report](../reports/opposite-teeth.json) or [download the closest pairs and motion records](../reports/opposite-teeth.json.gz). The 5,120 new launches and 80 control launches matched their second traversal on the Spark. Each traversal used 1,801,800,000 integration steps. Clearance accounted for all 1,044 failures. All 16 previously measured nominal controls matched exactly. A second calculation checked the signed loads, atom distances, grades, switch counts and all five loads from the raw records.

## Reproduce the comparison

Use the [research environment](../AGENTS.md#checks) with the checked native kernels. The two passes reverse the submission order and the order within each wheel. Each pass has 5,200 launches. The archived check only needs one set of results.

```sh
tool=scripts/workshop/opposite_teeth.py
plan=fead97fba7fbd8884e2ec6da6e147c87d054c90eecbcbdb8c9230d58db88079c
python "$tool" control
python "$tool" redraw
python "$tool" measure --plan "$plan" --workers 2
python "$tool" repeat --plan "$plan" --workers 2
python "$tool" verify --plan "$plan"
python "$tool" check --plan "$plan"
```

Use `draw` to create the initial plan in an empty destination. Use `record` in place of `verify` when the result files are absent. The [portable scorer](../src/atompile/opposite_teeth.py) takes one Boolean per drawing, brake index, opening and integration step. The [simulator](../src/nanollm/workshop/opposite_teeth.py) also checks the source and native code identities, installation, launch histories and closest pairs.

The [Contact Checks reader](contact-checks.md) groups measurements for the same wheel, start and brake across time steps. It preserves the selection rules for all three studies.

[Three Neighbors](three-neighbors.md) crosses the three suspected sites in a new panel to test the pattern directly.

## Test the pattern on new wheels

The [three-site intervention](three-neighbors.md#how-often-did-the-rule-miss) varied all three proposed sites together. It recovered the expected pattern on 16 new backgrounds, including every predicted switch at 925.925 pN nm. The three settings all used opening 0.
