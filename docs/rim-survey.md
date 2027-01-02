# Which wheels did the shortlist miss?

The first [two-cut screen](five-brake-design.md#does-the-leader-stay-ahead) promoted the 24 highest-ranked double changes out of 1,080. The leader at 20 fs dropped from 91 to 74 joint passes under the two finer settings. The 18th drawing became the engineering entry, with 82. Would a wheel outside those 24 have scored higher?

This is a follow-up prompted by the reversal. **The original entries and their scores stay fixed.** The full survey spends more simulations. We already knew the coarse results and 26 fine measurements when we wrote the [plan](../configs/rim-survey.json). The original direct runs were under way. We will use the field data alone to choose any new entries.

## Count all orientations

There are 48 single changes and 1,080 double changes. Add the unchanged Uniform gear for 1,129 wheels. Only 73 distinct patterns remain up to rotation. Keep the orientation because we use a fixed set of starting angles. This is a search near one drawing. For generalization use the [480 random questions](fine-cuts.md).

Reuse the 26 wheels measured in the earlier fine simulation. Repeat Uniform as a check. Measure the remaining 1,103 wheels at both 5 and 1.25 fs on the same fine fields. Run the full calculation twice on the Spark, reversing the order of the wheels, step limits and launches. Each traversal including the control consists of 1,413,120 integrations. Require every pass mask, energy sum and trajectory digest to agree.

For each wheel, count starts that pass all five brakes at both fine settings. Keep all 128 starts in the denominator. Break ties first by the sum of the two [credit totals](five-brake-design.md) restricted to those same starts, then by smaller drawing code. The primary question is whether a double change outside the earlier shortlist can **exceed 82 joint starts**. A new winner on a tie has a separate interpretation.

## Two nominations before direct testing

- **Full search** uses the same order on all 1,080 double changes as the earlier search used on 24. Record what each smaller coarse shortlist would have found. Also report the single changes separately.
- **Matched work** allows either one or two changes. Beat Uniform on both separate counts and on the joint count. For each time step, sum work at uniform speed over the joint starts shared with Uniform and divide by the corresponding sum of charged input. Require at least one shared start and improve that ratio on both grids. Compare the stored integer energy sums by cross multiplication. Among eligible wheels, first minimize the number of Uniform’s joint starts lost. Then follow the joint count and tie rules above. Keep this nomination empty if there is no such wheel.

Freeze these nominations before scoring with direct contact. Reuse original results for any earlier finalist. Each other distinct entry faces all 1,280 [direct launches](five-brake-design.md#test-motion-directly) twice, with the same tests on the unrounded work and the starts shared with the original gear. Report each nomination separately. Even agreement at both settings leaves questions about smaller steps, deformation, temperature and sustained operation.

## Reproduce the field comparison

The [runner](../scripts/workshop/rim_survey.py) reads the original [indexed fields](indexed-motion.md). Set `FIELDS` to their directory. Before preparing a new shortlist the Spark replayed all 1,280 earlier launches per control in both orders for Uniform, the learned entry and the original search entry. Every result matched.

The search gear passed the three count tests on the fine fields. Its matched work fraction increased by 0.0100 percentage points at 5 fs and fell by 0.0081 percentage points at 1.25 fs. The learned gear had seven gains and twelve losses in the joint count. Neither qualifies under the matched work rule. We know this before surveying the other wheels. These observations come from the fields. The direct checks remain separate.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
survey=scripts/workshop/rim_survey.py
python "$survey" control --fields "$FIELDS"
python "$survey" plan
python "$survey" review
```

Use `plan` only in a new run. For the [published roster](../reports/rim-survey-plan.json), set `PLAN` to `977b41a00f0f513fdcf8295d9af03e30722e147fd2078e155960541ff3898048`. Supply an unused working directory for `WORK`. Each block belongs to the exact drawing, methods and study. A repeat checks the first observation before accepting any saved result.

```sh
for phase in measure repeat record verify
do
    python "$survey" "$phase" --plan "$PLAN" --fields "$FIELDS" \
        --root "$WORK" --workers 6 || exit 1
done
```

With the published reports, use `python "$survey" review` and `python "$survey" check --plan "$PLAN"` to repeat the selection and [grading](../src/atompile/rim_survey.py) without integrating again.

## Check the nominations against direct forces

Supply the digest of `reports/rim-survey.json` in `FINALISTS` and the digest of the original `reports/brake-finals.json` in `PRIOR`. The [second runner](../scripts/workshop/survey_contact.py) measures only new choices, once per distinct wheel and traversal. If the two routes select the same wheel they share every physical observation. An absent matched nomination has no decision. The verified results from the first search remain in their original report.

```sh
test_rims=scripts/workshop/survey_contact.py
for phase in measure repeat
do
    python "$test_rims" "$phase" --finalists "$FINALISTS" --workers 8 || exit 1
done
for phase in record verify check
do
    python "$test_rims" "$phase" --finalists "$FINALISTS" --prior "$PRIOR" || exit 1
done
```

For a published result, use just the last `check` command. It recomputes the earlier and newly proposed [direct comparisons](../src/atompile/survey_contact.py) from their archived launches. Repetition on one host tests reproducibility on that machine. It does not establish accuracy under other contact laws.
