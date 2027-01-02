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

## What did the shortlist miss?

**Four of the omitted double changes beat 82.** Just two of the original top 24 were still in the top 24 on the finer fields. The original coarse leader fell to 426th. The best on the finer fields had ranked **395th**. This explains why repeating only the first few entries is risky even for a small change to a single drawing.

| Double changes kept in coarse order | Best drawing at both finer steps | Coarse rank | Joint passes / 128 |
| ---: | --- | ---: | ---: |
| 1 | `0000010100000000` | 1 | 74 |
| 8 | `0000000001000100` | 4 | 80 |
| 24, 48 or 96 | `0000000103000000` | 18 | 82 |
| 192 | `0000000003000010` | 118 | 83 |
| 384 | `0000000100001000` | 215 | 84 |
| 768 or 1,080 | `0000000000001001` | 395 | 85 |

Among 1,128 edits, 70 beat Uniform on joint passes. Three also beat both separate counts. Only one of those three improved the fraction of input converted to uniform work on the same successful starts at both steps. It also ranked second by joint passes alone.

| Entry | 5 fs | 1.25 fs | Both | Gained / lost vs Uniform | Matched change at 5 fs | At 1.25 fs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 82 | 89 | 78 | 0 / 0 | — | — |
| Full search `0000000000001001` | 89 | 88 | 85 | 11 / 4 | +0.00824 pp | +0.01025 pp |
| Matched work `0000000100001000` | 90 | 90 | 84 | 11 / 5 | +0.00245 pp | +0.01585 pp |

These are the two nominations for direct testing. The changes are in percentage points on 74 shared starts for full search and 73 for matched work. The original [engineering and model entries](five-brake-design.md#test-motion-directly) keep their original scores. All four entries use the same mass budget. The two new drawings come from exhaustive search.

The [report](../reports/rim-survey.json) and [launch archive](../reports/rim-survey.json.gz) cover 1,413,120 new integrations per traversal including the Uniform control. Both traversals on the Spark agreed. A separate calculation from the masks and integer energies recovered both nominations. The initial report writer used `prior` twice and stopped after writing the compressed measurements. The revised writer checked that file against both traversals without replacing it. The report stores the original `runner` and the corrected `writer` digests separately. The earlier simulation settings are under `transfer` and the earlier nominees under `prior`.

## Inspect the search budget

Open the [interactive shortlist](../site/cut-results.html#rim-395) in a checkout or an updated gallery build. Set the slider to 24 and choose **Inspect #18** for the original search result, or to 384 and choose **Inspect #215** for matched work. Choose **Full search** to see the wheel with 85 passes. **View gear and starts** opens the corresponding cut pair and the measurements for its starting positions. The [reader guide](../site/README.md#how-far-down-the-shortlist) covers keyboard controls, sharing a rank, and interpreting the exported credits and integer energy sums.

The [gallery receipt](../reports/gallery-rim-order.json) covers 1,445,120 field integrations, counting each orientation and step once. It combines the earlier 26 orientations and the 1,104 from this survey after checking that the repeated Uniform control agreed. The two fine resolutions cover 144,512 distinct wheel and start pairs. The [browser check](../scripts/check_gallery_rim_order.py) reads the release ZIP offline and verifies the ranking at every possible budget.

## Find a wheel in Fine Brakes

Use the [Fine Brakes example](fine-cuts.md#compare-an-individual-start) to look up the winner under any shortlist budget and see how many of the same starts survived direct contact. The `ranking/repeat` table has one row per change and no control row. The two ranks are within the same number of edits. For each fine setting the candidate and reference share a set of successful starts. The order of the two integer sums in each `*_micro_eV` pair is uniform work followed by charged input. Use 64-bit integers for these sums and arbitrary-precision integers for their cross products.

## Which search results earn a third time step?

A [third 1 fs calculation](third-grid.md) can change the verdict on a start that passed at both earlier steps. We [fixed this follow-up](../configs/survey-grid.json) during the repeat traversal, before scoring the direct tests on either search result.

A nomination must first pass the original joint comparison against Uniform using direct contact at 5 and 1.25 fs. This includes the matched efficiency check. A wheel that misses has already failed the three-step rule. Publish both decisions. For each wheel that passes, repeat the 640 launches at 1 fs twice, reversing their order. Reuse Uniform’s 640 launches from Brake Steps and Third Grid.

To qualify, a wheel must also keep more starts than Uniform at 1 fs, keep more starts across all fifteen settings together and improve efficiency on the shared fifteen-setting passes at every time step. The same start must work at **all five brakes**. An empty intersection or a tie fails. The question is whether at least one of these two previously selected search results qualifies. There are no replacement nominations. This test of the search leaves the model comparisons separate.

Use the [selection check](../scripts/workshop/survey_grid.py) with `CONTACT` set to the SHA-256 of `reports/survey-contact.json`. Run `plan` first in a checkout without the follow-up plan. A checkout with a recorded plan only needs `review`.

```sh
PYTHONPATH=src python scripts/workshop/survey_grid.py review --survey "$CONTACT"
```

The check recalculates the earlier fine field selection and the two-step direct verdicts. The plan preserves the two count changes, the change in their intersection and the two changes in matched work for **each** entry. In `qualified`, false means the earlier test ruled the candidate out. A null means the 1 fs result is needed.

## Did direct contact preserve the ranking?

**No.** The drawing with 85 starts on the fine fields fell to 79 when we computed contact forces directly. The matched-work choice kept a count of 84 but exchanged five successes for five different ones. There were 71 starts that worked for both that gear and Uniform on both direct grids.

| Drawing by original coarse rank | 5 fs | 1.25 fs | Both | Gained / lost vs Uniform | Matched change at 5 fs | At 1.25 fs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 82 | 89 | 81 | 0 / 0 | — | — |
| Full search #395 | 88 | 84 | 79 | 6 / 8 | −0.00148 pp | +0.01367 pp |
| Matched work #215 | 93 | 89 | 84 | 13 / 10 | +0.01525 pp | +0.03346 pp |

The second gear is interesting for a specific reason. It increased the fraction of input converted to uniform work on the shared starts at **both** steps. Its intersection grew by three starts. Yet it only tied Uniform at 1.25 fs. It gained 12 starts there and lost 12, so equal counts hide 24 changed outcomes. The original comparison requires a strict count increase at each step as well as in their intersection. Neither nomination passed.

The [direct report](../reports/survey-contact.json) checks both traversals of 2,560 new launches, or 866,880,000 integration steps per traversal, against the original 1,280 Uniform launches. We separately recomputed both comparisons from the [recorded trajectories](../reports/survey-contact.json.gz). The changes in the last two columns use 73 and 71 shared starts respectively. They are percentage points.

## How much does another edit depend on the first?

We used the earlier measurements to [reconstruct all orders of six edits](restore-symmetry.md#do-the-edits-help-one-at-a-time). Adding the change at site 11 first cost three starts. Adding it last gained seven.

## Does either search result advance?

**Neither.** The [third-step decision](../reports/survey-grid-plan.json) calls for zero more launches. Full search lost five starts against Uniform at 1.25 fs and two on the intersection. Its matched work also fell at 5 fs. The matched-work entry gained 11 starts at 5 fs and three on the intersection, but gained zero at 1.25 fs. Adding a 1 fs measurement cannot turn that tie into a strict win on the earlier grid.

We recomputed both decisions from the recorded loads. This closes the registered comparison for these entries. It does not predict the number of starts either wheel would pass at 1 fs.
