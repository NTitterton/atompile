# Why did a working edit lose its win?

[Preserve](protected-starts.md#which-repairs-survived-both-finer-tests) counted an edit as a win if it fixed a failed launch without spoiling any working one. Of the **152** self-play wins in the original screen, **33** qualified at 5 fs and 31 at 1.25 fs. A finer test changed three things at once. We can now separate them by varying one setting at a time.

## Which edits?

Use every original win by the two designers in the primary comparison. The estimate made 185 successful repairs, self-play made 152 and they both won on 118 drafts. On 108 of those they chose the very same edit. That leaves **229 distinct repairs to 219 drafts**, or 448 drawings including the originals. Use each repair once in the pooled comparison. Also show both methods separately with their shared choices included.

We already know that 49 of these repairs win at the 5 fs setting and 48 at 1.25 fs. That was the reason to run this [follow-up](../configs/repair-sensitivity.json). We selected initial successes and deliberately excluded initial failures. This comparison can explain how accepted edits lost their wins. It cannot measure how many new ones a change of settings would introduce.

## Change one setting at a time

Use all eight combinations. Read [the settings](../reports/repair-sensitivity-plan.json) from left to right.

| Bit | Setting | 0 | 1 |
| --- | --- | --- | --- |
| First | Contact grid | 2,048 angles × 351 lags | 4,096 angles × 701 lags |
| Second | Follower inertia | Update moments from the tooth changes | Rebuild the full assembly |
| Third | Integration step | 20 fs | 5 fs |

The contact field is sampled at different spacings, keeping the same eight values at each location. Only the follower’s inertia can change between the two assembly calculations. In 283 drawings both values are identical. The other 165 differ by at most three floating-point spacings. This gives a way to test sensitivity to tiny perturbations as well as to the larger change of grid.

Each drawing has 128 launches. The original 20 fs calculation is `000`. The 5 fs repeat on the full grid with the complete assembly is `111`. The [runner](../scripts/workshop/repair_sensitivity.py) must reproduce the original pass flags, spare margins and full trace digests at both ends. The two calculations of inertia must give identical traces whenever they provide identical inputs. Repeat all **458,752** launches in reverse traversal order and compare every result before scoring.

## How to read a change

The primary question is how many accepted repairs fail when we change only the first bit, only the second, or only the third. A single proposal can appear in all three answers. Keep the original and edited gear at the same settings throughout each comparison.

For a separate accounting, start at `000` and change each of the three settings once, ending at `111`. At each change, subtract wins recovered from wins lost. Average the contribution of each setting over all six orders. The [scorer](../src/atompile/repair_sensitivity.py) requires the three means to add to the observed net loss. A negative contribution means the change recovered more wins than it lost on average. These contributions depend on the settings and selection rule.

The 1.25 fs launch masks already exist. Use them to recheck the stricter rule requiring a common gain and no loss at either fine timestep. Keep that rule separate from the single-step comparisons.

## Repeat this study

Use the same [motion fields](launch-repair.md) and project environment as Preserve. Set `FIELDS` to the indexed field folder and `WORK` to a new working directory.

```sh
study=scripts/workshop/repair_sensitivity.py
plan=58b896b3114b4ff43211d9008dbf26d0090b10cd1f59582302c361fc53e5cfe5
python "$study" inspect --plan "$plan"
for pass in measure repeat verify
do
    python "$study" "$pass" --plan "$plan" --root "$WORK" --workers 2 --fields "$FIELDS"
done
python "$study" check --plan "$plan"
```

To build the plan from the earlier archive, use `plan` with a fresh plan path. For a fresh result use `record` before `verify`. The final `check` uses the published masks and recorded trace digests without running the integrator again.
