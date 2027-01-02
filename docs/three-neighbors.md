# Can three neighboring teeth predict a clearance failure?

At opening 0 in [Opposite Teeth](opposite-teeth.md#a-pattern-in-the-neighboring-cuts), the cut at site 10 separated the 16 drawings that could not be repaired from the 14 that could and the 34 that already worked. After a 0.1% increase in brake rating, the partial repairs with cut 2 at site 8 still worked. The other ten failed.

We found that pattern after seeing the results. Those wheels varied sites 1 and 9. The other 14 positions were fixed within each background. An unobserved difference elsewhere on each wheel could have explained the pattern. This test keeps those other positions the same while varying the proposed three.

## Predict every outcome before turning a gear

Take a 16-tooth follower at opening 0 and drive it in reverse from rest at prescribed speed. Read cuts at sites **8, 9 and 10**, numbered from zero. Require the same prediction at both 5 and 1.25 fs.

| Cut at 10 | Cut at 9 | Cut at 8 | 925 | 925.925 | 929.625 pN nm |
| --- | --- | --- | --- | --- | --- |
| 0 | Either | Any | Fail | Fail | Fail |
| 1 | 1 | Any | Fail | Fail | Fail |
| 1 | 0 | 2 | Pass | Pass | Fail |
| 1 | 0 | 0, 1 or 3 | Pass | Fail | Fail |
| 2 or 3 | Either | Any | Pass | Pass | Pass |

The [protocol](../configs/three-neighbors.json) fixes **16 unseen backgrounds**. For each one, take all four cuts at site 8, two at site 9 and four at site 10. Keep the other 13 positions unchanged. Each setting therefore has 32 predictions per background. The rule predicts 20, 17 and 16 successes as the brake increases.

Draw 32 bits at a time with Python's Random seeded at 270102201. Interpret the result as a 16-digit base-four rim with leading zeros, then leave 8, 9 and 10 open. Reject a family if any member has at least 14 zeros, fails the earlier balance screen, has a rotation in the history, or shares a rotation with any other accepted completion. Include all [Reward Steps](reward-steps.md) test options and its exclusions in the history, so draw the backgrounds after those questions are public.

## What counts as a counterexample?

**One wrong prediction anywhere rejects the rule as stated.** That includes a disagreement between integration steps. Count exact backgrounds, missed successes, predicted successes that fail, agreement by brake and the smallest margin to the clearance floor. Keep each wheel, its brake settings and both integration steps together. A match across all 3,072 launches would be evidence for this tightly defined set of measurements. It cannot establish the rule for a continuous range of loads, a flexible machine or another starting direction.

Use the original direct contacts, fixed shafts, 81.5 Å spacing, −5.75 Å axial offset, half-pitch ramp and 16 pitches at 42 ps per pitch. Preserve the 0.68 separation threshold in units of pair contact length, 80 eV supply limit and every other [launch test](five-loads.md). Repeat in reverse order. Four historical backgrounds, indices 0, 14, 15 and 30, supply controls across the three brakes, two integration steps and all four earlier assignments at opening 0. Controls never enter the score.

The [pass or fail forecast](tooth-grades.md) will compare the trained designers and original model on these interventions. We will publish all forecasts before the new simulations.

## Reproduce the controls and comparisons

With the [native contact build](../AGENTS.md#checks), run the first two commands to check the archived controls and rerun the same simulations. On the Spark the 96 new control launches reproduced all 44 passes and 52 failures, including the archived closest pairs. The command `check-controls` works from saved measurements alone.

```sh
export PYTHONPATH=src
script=scripts/workshop/three_neighbors.py
python "$script" check-controls --workers 2
python "$script" control --workers 2
```

Use the SHA-256 of `reports/reward-questions.json` as `PREVIOUS` to regenerate the panel with `redraw`. For a fresh plan use `draw` first. Publish the drawings and [forecast responses](tooth-grades.md) before trying a direct launch on the new backgrounds. Set `PLAN` to the SHA-256 of `reports/three-neighbors-plan.json`.

```sh
python "$script" redraw --previous "$PREVIOUS"
for phase in measure repeat record verify
do
    python "$script" "$phase" --plan "$PLAN" --workers 4 || exit 1
done
```

Use `record` only with new output paths. To check an existing release use `python "$script" check --plan "$PLAN"`. The [implementation](../src/nanollm/workshop/three_neighbors.py) verifies all six records per wheel and reconstructs the location and atom identities at each closest approach. The [rule scorer](../src/atompile/three_neighbors.py) records every disagreement and its background. A false pass means the rule predicted success and the launch failed.

## The proposed pass pattern

The [registered drawings](../reports/three-neighbors-plan.json) use 16 backgrounds and all 32 allowed triples within each background. For example, `01232202XYZ00301` keeps the 13 outer cuts fixed. The proposed rule predicts that inserting `001` works at the lightest brake only, while `201` also works at the middle brake. Each prediction covers both step sizes.

All 512 wheels are distinct up to rotation. A separate draw recovered the same 16 backgrounds and checked each wheel against 345,126 prior rotation classes and the balance filter. The first 16 draws all qualified.

| Brake (pN nm) | Predicted successes out of 512 wheels | Predicted failures |
| --- | ---: | ---: |
| 925 | 320 | 192 |
| 925.925 | 272 | 240 |
| 929.625 | 256 | 256 |

These are forecasts. The 1,536 wheel and brake combinations require 3,072 launches per traversal. Use `PLAN=c5b1aaf1c7504b42abcade89e64a846ffd8824204703f799a2958ab5349f3517`.

## Read the forecast tables

[Download Triple Starts](https://huggingface.co/datasets/nicktitterton/atompile/tree/triple-starts) to get the prompts, binary digit scores, original machines and direct launch records. The archive manifest SHA-256 is [`f0bc6694f306c98491372d2e0be55b5e4a5a6035712914df69e906a6a517754f`](https://huggingface.co/datasets/nicktitterton/atompile/blob/60230d41a757e59bcfd78219121c6723983cb9a4/manifest.json).

To try the task without the answers, request only the examples prompts. Every row describes 16 possible cuts in context. Index `j` of `options` refers to the same drawing as index `j` of `drawings`. The last character of each option is the marker where the model read the two digit scores.

```sh
python scripts/download_tables.py triple-starts --table questions examples --limit-mb 5
```

Use the full snapshot for the example below.

```sh
python scripts/download_experiments.py triple-starts
```

```python
from atompile import triple_starts as trial

db = trial.evidence("artifacts/experiments/triple-starts")
prompt = next(trial.questions(db))
print(prompt["context"], prompt["options"][0], prompt["pass_digit"])
held = list(trial.decisions(db))
for method in ("prediction", "examples_base", "examples_league", "rule_league"):
    print(method, sum(r[method] == r["passed"] for r in held), len(held))
```

Here `prediction` is the three-site rule. `examples_league` and `rule_league` are the self-play designers with the historical examples alone and with the explicit rule added. For each of the 1,152 held cases, `passed` requires a pass at both step sizes. Use `trial.decisions(db, "shown")` for the 384 other cases. They have new machines, but their triple already appears in the prompt.

A full `trial.replay(db)` checks the 245,760 raw digit scores against both traversals, rebuilds each capped gear and verifies the [closest atom pair](contact-checks.md) at the recorded instant for every seated launch. It then recomputes both comparisons. It uses the packaged measurements and runs on CPU. A complete repeat of the motion requires the simulator.

## How often did the rule miss?

**Zero times on 512 new gears.** Every one of the 16 backgrounds gave exactly the predicted pattern across all three brake settings. The two time steps agreed on all 1,536 gear and brake combinations.

| Brake (pN nm) | Passes at 5 fs | Passes at 1.25 fs | Predicted per step | Wrong predictions |
| ---: | ---: | ---: | ---: | ---: |
| 925 | 320 | 320 | 320 | 0 |
| 925.925 | 272 | 272 | 272 | 0 |
| 929.625 | 256 | 256 | 256 | 0 |

The clearest test is the difference between `001` and `201`. At the middle setting the first failed and the second passed on every background, even though only site 8 changed. At the lightest setting both worked and at the heaviest both failed. This is a repeatable way of changing the grade with one edit in this setup.

The [direct contact measurements](../reports/three-neighbors.json) include 1,696 successes and 1,376 failures. All failures violated clearance. The closest approach to the margin missed by about 0.000102 times the pair contact length, on `0322202200113222` at 5 fs. Both traversals of 1,064,448,000 steps agreed. A separate recount from the [launch records](../reports/three-neighbors.json.gz) recovered every grade.

This checks a rule about **one particular launch**, in reverse from rest, at opening 0 and prescribed speed. The other sites could matter under a different mounting, a different opening, a torque drive or a change in the pass threshold. The 3,072 measurements share only 16 backgrounds. A test of another setting needs its own predictions.

## Did the model follow the pattern?

On 1,152 unshown combinations, [the GPT-OSS designers](tooth-grades.md#did-the-designer-recognize-a-working-launch) scored below the constant pass prediction. The exact three-site rule was the only entry to get every launch right.
