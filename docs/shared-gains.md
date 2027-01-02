# Can one gear repair recover the same launch five ways?

[Repair Budget](repair-budget.md) found two edits whose original demonstration of a gain survived both shorter steps. The eleven teams selected just 13 distinct edits on that panel. Were other improvements available? What happens if we also recompute contact directly?

## Count all 1,536 opportunities

We used the 32 original [One Inspection](one-inspection.md) drafts with complete field measurements. Each has 48 possible edits and 128 launches per drawing. For each setting, start from the **original gear's own working launches at that setting**. An edit is strict if it keeps all of them and gains at least one launch. A shared gain requires the very same launch to change from failure to success everywhere.

This is a retrospective search. We knew the field counts and the results of the earlier direct inspections before we registered the [full launch comparison](../configs/shared-gains.json). The [screening report](../reports/shared-gains-plan.json) lists every qualifying edit. We verified it by reading the proposals in the other order and with a separate calculation based on the raw bit masks.

| Criterion | Drafts with at least one edit | Edits |
| --- | ---: | ---: |
| Strict at 20 fs | 22 | 33 |
| Strict at 5 fs | 14 | 30 |
| Strict at 1.25 fs | 21 | 37 |
| Strict at both shorter steps | 7 | 11 |
| Strict at both shorter steps with a shared gain | 6 | 10 |
| Strict at all three field settings | 5 | 6 |
| Strict at all three with a shared gain | 3 | 4 |

**Four of the 33 improvements at 20 fs** recovered a common launch while preserving every existing pass at the two finer resolutions. The grid changes as well as the timestep between the original and the shorter tests. This screening has access to every alternative. A player with 128 calls sees only part of one row of the comparison.

## Take all six edits into direct contact

Keep both edits whose gains change identity. They can pass the direct checks and the strict five-setting rule but cannot recover an identical launch at all five settings. Rows use zero-based draft, edit and launch indices. The two changes on draft 26 are alternatives to the same original.

| Draft | Edit | Before | After | Gains common to the three fields |
| ---: | ---: | --- | --- | --- |
| 1 | 36 | `2232231133113210` | `2232231133110210` | 4, 87, 93, 118 |
| 2 | 21 | `0331102030133203` | `0331102130133203` | None |
| 24 | 12 | `2222330113112003` | `2222030113112003` | 45, 76, 125 |
| 26 | 39 | `1222100012100311` | `1222100012100011` | 63 |
| 26 | 45 | `1222100012100311` | `1222100012100310` | 63 |
| 28 | 12 | `3200030133212112` | `3200130133212112` | None |

The [runner](../scripts/workshop/shared_gains.py) takes the union of these 11 drawings. For each one, integrate all 128 starts with the [same direct solver](../src/nanollm/workshop/inspection_checks.py) at 5 and 1.25 fs. This means 2,816 integrations per traversal. Repeat all of them in the other order. Compare every overlapping start to the earlier direct inspections, including the raw trajectories. Those earlier observations give a numerical control.

The [primary score](../src/atompile/shared_gains.py) is the number of edits with zero losses at every setting and at least one common gain across all five. Also report how many improved at both direct steps with or without a common gain. This is a rigid contact test of one simulation setup. Repetition on one host and variation of numerical parameters cannot establish physical reliability.

## Which gains held up?

**None of the 1,536 edits** saved the same launch at all five settings while keeping every previous pass. One improved the count without losses at each setting. The distinction matters when the designer promises a fix for a specific failure.

| Draft | Edit | Passes at 5 fs | Gains / losses | Passes at 1.25 fs | Gains / losses | Gains common to all five |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 36 | 105 → 114 | 9 / 0 | 106 → 113 | 8 / 1 | 4, 87, 93, 118 |
| 2 | 21 | 109 → 109 | 0 / 0 | 109 → 109 | 2 / 2 | None |
| 24 | 12 | 110 → 113 | 3 / 0 | 111 → 112 | 3 / 2 | 45, 125 |
| 26 | 39 | 112 → 114 | 2 / 0 | 113 → 113 | 1 / 1 | 63 |
| 26 | 45 | 112 → 113 | 1 / 0 | 113 → 113 | 1 / 1 | 63 |
| 28 | 12 | 109 → 112 | 3 / 0 | 109 → 112 | 3 / 0 | None |

Draft 28, edit 12 kept every passing launch and saved 78, 84 and 101 at **both direct steps**. Its three field tests had no common gain. Conversely, draft 1, edit 36 saved launches 4, 87, 93 and 118 in all five tests. Its apparent improvement from 106 to 113 at 1.25 fs hides the loss of launch 116. This edit would be attractive under some other objectives.

The [report](../reports/shared-gains.json) contains the exact gain and loss indices for both direct tests. Both orders of the [raw integrations](../reports/shared-gains.json.gz) agreed on the Spark, with 953,568,000 integration steps per traversal. The 23 overlapping wheel and launch pairs matched the earlier direct checks at both step sizes. An independent count from the original field masks and direct records recovered the same outcome. This is the full search on these 32 drafts under the rule above. It does not rule out improvements on other gears.

## Reproduce the comparison

Use the [native contact build](../AGENTS.md#checks) and the One Inspection reports. Starting with published files, the following commands regrade the evidence. No GPU is required.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
script=scripts/workshop/shared_gains.py
plan=3bb3561200990499ba3581ea9a7cc3520d5aeb5b32626aed737fc9feefa79743
python "$script" review
python "$script" check --plan "$plan"
```

To make a new measurement, use a separate checkout with the original input reports and empty output paths. Use the digest printed by `plan` as `$plan`. Set `WORK` to an unused work directory.

```sh
python "$script" plan
for phase in inputs measure repeat record verify
do
    python "$script" "$phase" --plan "$plan" --workers 4 --root "$WORK" || exit 1
done
```

The [Contact Checks reader](contact-checks.md) groups measurements for the same wheel, start and brake across time steps. It preserves the selection rules for all three studies.
