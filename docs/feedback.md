# Can shaft speed feedback protect a 4:1 drive?

Use the [scheduled winner](four-to-one.md#can-a-different-layout-and-torque-schedule-survive-more-starts) of the preceding game. That design knows the commanded load before startup. A physical drive also has a changing speed. Does adjusting torque to the two shaft speeds improve the fraction of supplied energy that reaches the load, including failed starts?

## Lock the comparison

The [protocol](../configs/reducer-feedback.json) uses the same 198,230 sites, torque cap and mechanical limits as the layout search. Keep the winning layout, support, gain schedule and load unchanged. Treat the controller as an ideal external drive with access to two instantaneous speeds. This is a simulator study. It omits sensor noise, the energy of operating the controller and any physical construction for reading the speeds.

Let `u` be input speed divided by the signed target input speed. Let `v` be the corresponding fraction on the output. The shafts turn in opposite directions. When everything runs at target, both fractions equal one. At each reading set the torque multiplier to

```text
clip(scheduled_gain + speed × (1 − u) + relative × (v − u), 0, 1.5)
```

Maintain that torque for the next interval. Both halves of a velocity step use the same torque. The motor cannot apply reverse torque to brake the input. Sum signed torque times angular displacement at every step for the energy balance. Charge all positive motor work plus any decrease in the stored energy of the rotors, contacts and support. Do not credit recovered motor work. Require the same [mechanical checks](radial.md#release-both-constraints), including a maximum reaction of 8 nN. A failure receives zero delivery.

1. Use the original nine installations, 32 pitches and 10 fs steps for development. Compare sample intervals of 1 and 10 ps, speed coefficients 0, 3, 10, 25 and relative-speed coefficients 0, 2, 6, 18. Excluding two copies of the constant controller gives 30 policies. Repeat the constant control separately to check the motion calculation.
2. Reuse the [layout game's](four-to-one.md#can-a-different-layout-and-torque-schedule-survive-more-starts) self-play solver on these 30 rows. The adversary targets a triple from the nine starts, with equal weight on the uniform mean and the triple. Compare 16,384 rounds with a linear program. Shortlist the best pure strategy and the two remaining controllers with highest average probability.
3. Choose the controller on 17 installations at 5 fs, one nominal and two fresh blocks of eight. Average the mean over all 17 and the mean of the worst six. Break ties by the larger overall mean and then the ascending triple of interval, speed and relative coefficients. Each block contains four mounting disturbances, two faster overloads and two reversals from rest.
4. Freeze a control sequence for each signed load on its first development installation, using 5 fs steps. Use the nominal development start for the ordinary load. If a run stops early, use the scheduled gain for the rest of the sequence. Replaying the sequence on a disturbed installation measures how much can be achieved by timing alone. Keep the same sequence at finer steps and repeat it for longer durations.
5. Reserve 32 new installations and a separate nominal case. Compare active feedback, the earlier scheduled gain, the frozen sequence and a constant gain of 1.5. The primary quantity is the paired change in delivery including failures from scheduled to active at 5 fs. Also measure active minus replay. Resample installations in pairs within load type, 8,192 times. Report 5th and 95th percentiles. Repeat all measurements at 2.5 fs.
6. Extend the nominal case and the first new start of each type to 96 pitches without resetting. Report scheduled, active and replayed torque at 10, 5 and 2.5 fs. Recover the largest support readings against the entire atom list. These sensitivity checks do not add independent starts.

The same held-out installations can have highly correlated outcomes across time steps. The study leaves the language model, the scheduled controller selection and the earlier extrapolation benchmark untouched.

## Which controllers survived development?

Only **44 of 279** trials passed over 127,968,000 integration steps. Six passes were on the nine scheduled controls. The 30 feedback candidates accounted for 38 passes in 270 trials. None of the 62 reverse starts across the scheduled and active arms passed. The three feedback finalists all ignore the relative-speed term.

| Interval, ps | Speed | Relative speed | Starts passed / 9 | Delivery with failures | Which overload passed |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0 | 0 | 6 | 56.40% | First |
| 1 | 3 | 0 | 6 | 56.55% | Second |
| 1 | 25 | 0 | 6 | 56.40% | First |
| 10 | 25 | 0 | 6 | 56.01% | Second |

The first row repeats the scheduled command. At 1 ps intervals, changing the speed coefficient from 3 to 25 exchanged a support failure on the first overload for one on the second. This is why a mixture can improve the worst-case objective while individual controllers still pass the same number of starts.

The best single controller scored 0.282746 under the half-mean, half-worst-three objective. A linear program gave 0.354557 for the best mixture. After 16,384 rounds, the self-play lower and upper bounds were 0.354440 and 0.354810. The two 1 ps feedback settings in the table had about 49% and 50% of the average policy probability. Replaying the game on the Mac recovered the same three controllers, with the largest numerical difference in the solver output below 7 × 10⁻¹³. Validation will choose one fixed controller.

## How did the validation starts change the choice?

Across 51 trials on 17 starts, each candidate failed at least six. The mean of the worst six was zero for all three, leaving the ranking to overall delivery. The winner adjusts the scheduled torque every picosecond based solely on **input speed**, with coefficient 25 and no contribution from the output speed.

| Interval, ps | Speed coefficient | Nominal | Other mounts | Overload | Reverse | All starts | Delivery with failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 1 / 1 | 8 / 8 | 0 / 4 | 0 / 4 | 9 / 17 | 45.07% |
| 1 | 25 | 1 / 1 | 8 / 8 | 1 / 4 | 0 / 4 | 10 / 17 | 49.86% |
| 10 | 25 | 1 / 1 | 7 / 8 | 1 / 4 | 0 / 4 | 9 / 17 | 44.72% |

The two 25-coefficient controllers passed the same overload, the first one in the second block. Only the 10 ps controller failed clearance on the third disturbed mount. The winner failed the support check on the three other overloads and lost tracking on all four reverse starts. The scheduled baseline passed [8 of these 17](four-to-one.md#what-changed-on-the-next-17-starts). The controller selection used all 17 starts.

### How often did the controller hit the torque cap?

The winning rule was at the maximum gain of 1.5 on **10,477 of 13,440** samples from the three development installations used to record the commands. All recordings covered the requested interval. The reverse run finished with a phase violation.

| Command | Samples | At zero torque | At the cap | Mean gain |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 4,800 | 64 | 3,755 | 1.333 |
| Overload | 3,840 | 24 | 2,663 | 1.285 |
| Reverse | 4,800 | 74 | 4,059 | 1.380 |

With a scheduled gain of 1.4 the rule hits its upper bound as soon as the input falls 0.4% below its target. At gain 1.2 it takes a shortfall of 1.2%. The constant maximum-gain comparison tests whether larger torque alone accounts for the benefit.

## Did live feedback improve the drive?

**It rescued seven starts and lost two.** Across the same 32 installations and load commands, feedback raised credited delivery from 39.80% to 53.02% at 5 fs. The paired change was **+13.21 percentage points**, with a 90% interval of **+0.025 to +24.05**. The lower endpoint is close to zero. This is a modest sample from one design. The [complete results](../reports/reducer-feedback.json) include all 633 runs and 653,952,000 integration steps.

| Torque rule | Ordinary / 16 | Overload / 8 | Reverse / 8 | All / 32 | Delivery with failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scheduled gain | 13 | 2 | 0 | 15 | 39.80% |
| Live feedback | **15** | **5** | 0 | **20** | **53.02%** |
| Replay of the recorded torque | 11 | 0 | 0 | 11 | 28.91% |
| Constant maximum | 10 | 0 | 0 | 10 | 26.63% |

Here delivery divides load work by supplied work including net drawdown of stored energy. Give failures zero and keep the nominal calibration case separate. Every method passed that nominal start. Among the **13 installations where the scheduled and active controls both passed**, mean delivery decreased slightly from 84.81% to 84.34%. The main gain came from getting more machines to run.

The active controller spent 80.8% of its time at the torque cap. Leaving it there throughout led to 13 support violations, versus three with feedback. The live rule improved delivery over replay by 24.11 points (90% interval +13.40 to +34.77) and over the constant maximum by 26.39 points (+15.45 to +37.23). Under replay the torque sequence still depends on the load command but cannot respond to speed errors during the run.

Halving the step to 2.5 fs preserved **every one-turn pass and failure** on all 32 starts for all four controls. The live gain over the scheduled control was 13.22 points. Individual failure flags can still change. For example, the maximum-gain control had nine clearance violations at 2.5 fs and eight at 5 fs.

### Three consecutive turns

The live controller passed the nominal and first ordinary start at all three time steps. On that ordinary start the scheduled and recorded sequences both changed grade under refinement. The minimum pair separation, divided by the pair length scale, must stay at or above 0.68.

| Ordinary start, minimum separation / scale | 10 fs | 5 fs | 2.5 fs |
| --- | ---: | ---: | ---: |
| Scheduled gain | 0.6753 | 0.7018 | 0.6771 |
| Live feedback | 0.7025 | 0.7025 | 0.7025 |
| Recorded torque | 0.6977 | 0.6744 | 0.6963 |

None passed the first three-turn overload or reverse test. At 5 fs the active controller reached 9.94 nN during overload, above the 8 nN limit. In reverse, mean speed reached only 0.17% of target. These four starts cannot establish a durability gain across the whole test set.

To check the [readings](../reports/reducer-feedback.csv) against the [recorded runs](../reports/reducer-feedback-runs.json.gz), run the commands below. This recovers the controller selection, checks the work and gate calculations, and rebuilds the paired analysis without new integrations. The original integrations on the Spark recorded all-atom checks at the peak loads for the long runs. A record replay on both machines recovered the same analysis.

```sh
python scripts/feedback_results.py --verify
pytest -q tests/test_feedback.py tests/test_governor.py
```
