# A smaller rim on a lighter gear

The [five-chain repair](five-chains.md) passes the static test with room for just 0.31 millidegrees more travel in the most flexible direction. Switching its follower from tooth profile 963 to 975 takes another **1,249.824 Da** off the pair and gives the smallest diameter in the [187-profile library](small-rim.md). But the two edits shift the mass center in nearly the same direction.

## Three distances to check

Measure all three from the drawing, perpendicular to the shaft. Each change is a vector. A short change can still move a gear farther off center.

| What changes | Distance for the full repair with profile 975 |
| --- | ---: |
| Intact H16 to the new tooth cut | 0.01856 Å |
| After the tooth cut to the finished interior | 0.04997 Å |
| Intact H16 to the finished interior | 0.06176 Å |

Earlier drawing rules limited each edit to 0.05 Å. Keep both limits and add the same limit for the combined change. The intact H16 itself sits slightly off center. The finished repair would be 0.08722 Å from the shaft. Report that distance too, with a second leaderboard requiring it to be within 0.05 Å.

The **mass reference** is the same 136,335.168 Da pair as in [Five Loads](five-loads.md), with the original S8 and tooth profile 963 before removing any interior material. For this comparison the total allowance is 82.5% of that pair. We count hydrogens, both rotors and no external fixture. At the smaller diameter the full repair weighs 112,586.956 Da. We need to save **at least another 110.443 Da** and bring the gear back into balance.

## Choose drawings before applying force

Keep all **28 of the 32** subsets that pass the new geometric test. The two that already exceeded a single step still do. ABC and ABCDE now also exceed the combined limit.

Starting from all five chains, list each way to cut one, two or three short carbon paths whose immediate neighborhoods are disjoint. Also list each way to move a chain into a gap of the same length. Rebuild the caps, confirm the composition and check each edit in reverse. The geometric pilot used site positions and mass moments to establish that the search could reach both balance limits. No result from a new load test enters selection.

For every distinct composition choose two designs, which can coincide.

- **Spring** selects the one predicted to resist twisting the most after rebalancing the carbon spring network.
- **Shaft** selects the one with the mass center closest to the rotation axis, regardless of predicted stiffness.

Use the [published rules](../configs/balanced-rim.json) for ties and unresolved solves. Each chosen drawing gets the same [two static cycles](compliance.md#the-design-brief) in both directions at 1,000 pN nm magnitude. Repeat every state and independently check the forces and energy derivative. A passing follower has to deflect by 20–40 millidegrees at each load and return within tolerance. Keep incomplete trials visible.

The diameter is approximately 10.4155 nm, measured over atom centers. This fixture clamps the rim as one piece and holds the hub fixed. [Compact Drive](compact-drive.md) selects three drawings by mass, spring coefficient or their earlier repair history and tests each one against a brake. A pass here cannot establish how long a device would operate or whether it could be built.

## How many drawings reach the load test?

Of 5,709 candidate edits, 1,284 met the geometric rules. All of those had a resolved spring coefficient. Alongside them we considered all 32 earlier controls. Four controls were excluded on geometry and 23 were reachable as edits. That left **1,289 distinct admissible drawings** in the [inventory](../reports/balanced-rim-cuts.json.gz).

| Edit to the repaired interior | Considered | Admitted |
| --- | ---: | ---: |
| Move a chain at fixed mass | 488 | 47 |
| Remove one path | 32 | 10 |
| Remove two paths | 487 | 120 |
| Remove three paths | 4,702 | 1,107 |

Of 24 compositions, four have the same choice under both selection rules. The 44 distinct picks include four controls. After adding the remaining controls the [list for measurement](../reports/balanced-rim-plan.json) contains **68 gears**. Two runs on the Spark produced the same scores and nominations. In this group 57 meet the mass limit and 36 also have their mass centers within 0.05 Å of the shaft.

The smallest mass among the new nominations is 112,304.655 Da. At that mass, choosing the highest spring coefficient gives a 0.07255 Å shaft offset. Choosing the most centered design gives 0.04440 Å and a spring coefficient 1.53% lower. The spring values rank designs for a separate force-field test. They do not determine the pass.

## Reproduce the study

Use the [serial LAMMPS build](bevel-flex.md#reproduce-the-comparison) and keep its shared library path in `LIBRARY`. Point `STATES` at the original states when verifying, or use a fresh location for a new run. On a fresh run use `--record` first with the corresponding report destinations empty. The plan and final grade checks work without state files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
balance_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
file=scripts/workshop/balanced_rim.py
python "$file" plan --workers 2 --verify
set -- --plan "$(balance_digest reports/balanced-rim-plan.json)"
python "$file" measure "$@" --library "$LIBRARY" --root "$STATES" --verify
set -- "$@" --loads "$(balance_digest reports/balanced-rim-loads.json)"
python "$file" audit "$@" --library "$LIBRARY" --root "$STATES" --verify
python "$file" grade "$@" --audit "$(balance_digest reports/balanced-rim-audit.json)" --verify
```

Each proposed edit starts from the same full repair. The [reconstruction code](../src/nanollm/workshop/balanced_rim.py) applies cuts in the profile 963 numbering, maps the sites through the intact gear and rebuilds the profile 975 follower. Use `restore` with the plan digest to obtain all nominated parts in finished atom order. This protects the link between each measured state and its specific drawing.

## Which changes come from the teeth?

With the carbon deletions held fixed, 28 of the 32 controls have valid versions with **both** rim profiles. [Pair those versions](balanced-gears.md#how-to-compare-teeth-at-fixed-interior) using the carbon labels on profile 963. Check both decisions, then compare signed deflections among pairs with complete measurements.

## One repair clears both limits

**CD**, the control that restores just chains C and D, was the lightest static pass in the [tested set](../reports/balanced-rim.json). The pair weighed **112,412.754 Da** at a follower diameter of 10.4155 nm. That is 82.453% of the reference pair. The center was 0.04927 Å from the shaft and 0.02354 Å from the original center. Its peak twist over four pushes was 39.91450 millidegrees, just 0.08550 below the upper limit.

| Filter on the 68 measurements | Tested | Passed | Failed | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| Original and combined drawing limits | 68 | 4 | 58 | 6 |
| Also within mass budget | 57 | 3 | 49 | 5 |
| Also within shaft limit, any mass | 37 | 2 | 31 | 4 |
| Within both mass and shaft limits | 36 | 1 | 31 | 4 |

Every resolved failure bent too far at least once. There is no basis for calling CD the lightest possible design. We measured only 68 of 1,289 admissible drawings.

### What would a spring or balance ranking have picked?

At the same mass and composition as CD, the best spring estimate selected a drawing that twisted 40.00346 millidegrees, just outside the limit. Its center was also too far from the shaft. The best centered drawing had a 0.02554 Å offset and twisted 40.10579 millidegrees.

Across 24 compositions both rules picked the same drawing four times. Two other pairs had unresolved results. Among the 18 distinct fully resolved pairs, the spring selection twisted less 13 times, with a median difference of −0.171 millidegrees. Only the spring pick passed in one pair, only the shaft pick in one other, and neither in the remaining sixteen.

See the [raw cycles](../reports/balanced-rim-loads.json.gz), [load summary](../reports/balanced-rim-loads.json) and [independent checks](../reports/balanced-rim-audit.json). The [drive comparison](compact-drive.md#what-happened-on-the-brake) asks what happens when CD has to turn against a brake.
