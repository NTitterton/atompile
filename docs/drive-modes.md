# Where can two cuts make a difference?

On one training drawing you can choose among 16 completions. For each completion we test the same 128 starts, with five brake settings per start. Can a different answer turn a failure into a pass? Can it deliver more useful work at starts that already pass?

## Practice drawings

The [training simulation](five-brake-design.md#what-the-training-wheels-survived) covers 1,920 incomplete wheels. Each row below includes 16 openings. Count a pass only when all five settings work at that opening, with the same motor, direction and initial motion.

| Drive | Start | Passes out of 491,520 | Pass rate | Mean credit | Cases where a cut can flip the grade, out of 30,720 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prescribed speed | Rolling forward | 491,007 | 99.896% | 0.552012 | 193 |
| Prescribed speed | Rolling in reverse | 491,496 | 99.995% | 0.559069 | 12 |
| Prescribed speed | From rest, forward | 478,359 | 97.322% | 0.522379 | 795 |
| Prescribed speed | From rest, reverse | 465,111 | 94.627% | 0.512277 | 1,201 |
| Torque | Rolling forward | 102,186 | 20.790% | 0.193333 | 25,580 |
| Torque | Rolling in reverse | 78,402 | 15.951% | 0.147606 | 23,280 |
| Torque | From rest, forward | 70,367 | 14.316% | 0.128687 | 17,055 |
| Torque | From rest, reverse | 29,240 | 5.949% | 0.053188 | 8,400 |

The pass rate and credit columns count all 16 answers per question. Failed starts contribute zero credit. The last column groups those 16 answers together. Count one case when some answers work and others fail. For instance, only 12 pairs of drawing and opening have a choice that matters for pass or fail when rolling in reverse under prescribed speed.

Across all eight rows there are 245,760 pairs of drawing and start. All answers passed in 119,027 pairs, all failed in 50,217 and the choice made a difference in 76,516. **74,315 of those differences (97.1%) came from the torque motor.** Each drawing had between 23 and 61 starts where the grade could change. Even where the grade stayed constant, delivery could improve.

Across the population of 30,720 completed wheels, 22 of the 128 starts always worked and five always failed. That answers a different question. Most wheels in that population cannot be reached from any one drawing by filling just two blanks.

[Training totals](../reports/drive-training.json) · [Source](../src/atompile/drive_modes.py)

## Match the starts on held-out drawings

We chose this [breakdown](../configs/drive-modes.json) after examining the training trials, before recording decisions on the 480 new random drawings. It describes the existing [Two Cuts score](brake-players.md#what-would-self-play-add). The decisions, primary comparison, uncertainty calculation and nomination process stay fixed.

Compare the self-play designer with supervised, fixed-opponent and local choices separately. For each drawing pair the starts by opening, motor, initial motion and direction. There are 61,440 such pairs per comparison. Keep all 61,440, including the starts that fail on both sides. A successful start earning zero work still counts as a success.

| Which answer passed? | Contribution to the difference |
| --- | --- |
| Both | Difference in credited work, self-play minus control |
| Self-play alone | Add the self-play credit |
| Control alone | Subtract the control credit |
| Neither | Zero |

Use this accounting once for the 20 fs estimate and again for the [joint measurement](fine-cuts.md). At 20 fs divide the sum by the number of starts times one million. At the two finer settings, require ten passes on each side to call that side successful. Sum both credits for each successful side and double the divisor. For a single motor use only its 30,720 starts. Each motor has half the weight in the headline score. We will report all the groups together. None serves as a separate success test.

## Reproduce

From the repository root, use the project Python environment. The [reader](../scripts/workshop/drive_modes.py) recomputes the training table and checks all 491,520 opening payoffs.

```sh
export PYTHONPATH=src
python scripts/workshop/drive_modes.py practice
```

Once both reports are available, use the SHA-256 digests of `reports/brake-results.json` and `reports/fine-cuts.json` as `RESULTS` and `REFINEMENT`. The reader checks that both runs used the same decisions. It recovers the original total scores and pass counts from the component measurements. Use `--record` only to generate a fresh output.

```sh
python scripts/workshop/drive_modes.py test --results "$RESULTS" --refinement "$REFINEMENT"
```
