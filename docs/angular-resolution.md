# Will irregular teeth help if we sample the full turn more closely?

In [Mixed Teeth](mixed-teeth.md#what-happened-between-the-sampled-angles), we let the sixteen teeth of a gear differ at fixed mass and size. We could search all the combinations. The winner had 3.09% less torque error than the best uniform gear at 16 input angles per pitch. On a grid four times as fine, it had 5.24% more error. The problem was where we measured.

This follow-up gives regular and irregular designs a finer grid to optimize. **Can uneven teeth earn an advantage that survives between samples?** A single narrow spike in torque can make a large contribution to the total squared error. We need to check the chosen designs at angles that played no part in choosing them.

## What can change?

Keep the S8 driver, hollow H16 follower, 115,570.736 Da moving mass and axle mounting from the [original comparison](mixed-teeth.md#what-is-allowed-to-change). The load is ±925 pN nm and the target input torque is half that amount. Four choices of which surface row to keep give 4,294,967,296 assignments around the wheel. Reject the same 17,619 assignments that move the center too far. Keep the same static contact and equilibrium tests.

Use a single [plan](../configs/angular-resolution.json) for five searches. Take evenly spaced samples starting at zero across 16 driver pitches. The search grids include earlier angles we have already studied. At every angle, check all the local combinations at 1,401 possible lags between −0.35 and +0.35 tooth pitch. Interpolate to the zero of net torque at the output. We use this same lag solver for all five searches so that only the number of angles changes.

| Samples per pitch | Angles over one output turn | Load readings per drawing |
| ---: | ---: | ---: |
| 16 | 256 | 512 |
| 32 | 512 | 1,024 |
| 64 | 1,024 | 2,048 |
| 128 | 2,048 | 4,096 |
| 256 | 4,096 | 8,192 |

Minimize the number of failed positions first, then the sum of squared torque errors in units of 0.001 pN nm. Use the smallest base-four pattern to resolve a tie. Solve for allowed periods of 1, 2, 4, 8 and 16 teeth. A shorter period can win any family that allows it. Repeating one cut around the rim remains a legal choice even in the unrestricted search.

## Which result counts?

Commit the winners from all five searches before the check. For the main result, take the best uniform and the best unrestricted design chosen at 256 samples per pitch. Move the grid by half a sample. This gives 4,096 unseen angles. Build both complete atom lists, solve for both load signs at every new angle and refine each torque zero with 32 bisections. Report how often the gears failed to hold the load. Compare RMS torque error on the full turn only when there are no misses.

Also measure the two earlier Mixed Teeth winners, both extremes of each coarser search, and each allowed period at the highest resolution. Keep a single measurement for a drawing selected more than once. Check all original grid positions with interpolation and with bisection. For transfer, keep the drawings and use ±750 and ±1,100 pN nm. An improvement would describe a fixed mounting in a static rigid model. Operating power, friction, flexible response and durability require their own tests.

## Run the search

The [survey](../src/nanollm/workshop/angle_search.py) computes a local table for each of the 4,096 input angles in blocks of 32. It includes index zero. The second process walks each block backward and solves the two signs separately with the older [Mixed Teeth solver](../src/nanollm/workshop/tooth_loading.py). The two methods share the geometric decomposition and contact code. Require identical integer errors and stop reasons before combining the blocks.

For each coarser grid take every second, fourth, eighth or sixteenth row starting at zero. The [selection code](../src/atompile/angular_resolution.py) adds costs with identical sets of active teeth and solves the resulting ring in both directions. Verify each winner again on uncompressed data. Also enumerate all assignments for the four shorter periods. Check the full atom list, composition, mass and balance of every submitted drawing.

With the [native contact solver](../AGENTS.md#checks) built, set `WORK` to fresh local storage and use these commands. A new experiment needs new report paths or a checkout without an existing survey.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for action in survey pack
do
  for step in record verify
  do
    python scripts/workshop/angle_search.py "$action" --root "$WORK/even" --workers 2 --"$step"
  done
done
LIBRARY=$(shasum -a 256 reports/angle-library.json | cut -d' ' -f1)
for step in record verify
do
  python scripts/workshop/angle_search.py choose --library "$LIBRARY" --"$step"
done
```

For an existing checkout use only the verification steps on the matching records. The `choose` command needs the compact library and solver but no saved block files.

## Check complete gears between search angles

The [direct solver](../src/nanollm/workshop/angle_validation.py) measures the 8,192 angles in blocks of 256. Even indices are search positions and odd indices are their midpoints. Repeat the calculation in reverse order within each block, changing the batch size from 16 to eight. Use all six signed loads in both runs. Compare the full records before grading.

```sh
PICKS=$(shasum -a 256 reports/angle-designs.json | cut -d' ' -f1)
for phase in measure pack
do
  for step in record verify
  do
    python scripts/workshop/angle_validation.py "$phase" --root "$WORK/both" \
      --choices "$PICKS" --workers 2 --"$step"
  done
done
PROOF=$(shasum -a 256 reports/angle-validation.json | cut -d' ' -f1)
for step in record verify
do
  python scripts/workshop/angle_validation.py grade --choices "$PICKS" --proof "$PROOF" --"$step"
done
```

At the search positions the local and full interpolated errors must agree to 0.001 pN nm and match on failure reasons. The two old designs must reproduce the earlier refined measurements at all 1,024 shared angles in both directions. The [analysis](../src/atompile/angle_results.py) also reports the change due to refining the equilibrium at each search resolution. This separates errors from interpolation and errors from sparse angular sampling.

## Which drawings did the search select?

On the Spark, the [two calculations](../reports/angle-library.json) agreed on all 500,192 signed readings in the [local contact table](../reports/angle-library.json.gz). Of 4,096 angles, 251 had two relevant tooth groups and 3,845 had three. No combination missed a stationary solution. We used the same readings for each nested subset.

The [winning assignments](../reports/angle-designs.json) changed twice. **The three finest grids chose the same irregular pattern**. All five chose `0000000000000000` as the best uniform pattern. Below, both RMS errors are in pN nm. The reduction compares the two winners on the same search grid.

| Samples per pitch | Winning unrestricted pattern | Uniform RMS | Unrestricted RMS | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 16 | `3010100233132320` | 177.68461 | 172.19765 | 3.0880% |
| 32 | `0010100033101010` | 171.20810 | 171.16149 | 0.0272% |
| 64 | `0011100033101000` | 173.11248 | 172.84454 | 0.1548% |
| 128 | `0011100033101000` | 173.11059 | 172.86427 | 0.1423% |
| 256 | `0011100033101000` | 173.11086 | 172.86444 | 0.1423% |

The primary irregular follower has 9,362 atoms, including caps. It uses three types of tooth and has a full period of 16. Its center moved laterally by 0.04538 Å, below the 0.05 Å limit. This design differs from the one chosen at 16 angles. The union of all specified checks gave seven distinct drawings.

## Did the finer grid help?

**Yes, by 0.1424% on the unseen angles.** At ±925 pN nm the best irregular gear from the 256-sample search gave 172.86453 pN nm of RMS error on 4,096 midpoints. The best uniform gear gave 173.11104 pN nm. Both held the load at every midpoint. The largest absolute error also fell, from 919.806 to 787.460 pN nm.

Compare all seven designs on those same midpoints with refined lag estimates. Period is the shortest repeating block of teeth in each drawing. Tooth 0 is on the left. Errors are in pN nm. Pooling means squaring the errors over both signs, then taking the square root of their mean.

| Pattern | Period | RMS at +925 | RMS at −925 | Pooled RMS | Peak absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0000000000000000` | 1 | 170.80454 | 175.38722 | 173.11104 | 919.806 |
| `1010101010101010` | 2 | 170.32660 | 175.84841 | 173.10952 | 919.313 |
| `0010001000100010` | 4 | 170.56388 | 175.60779 | 173.10420 | 919.313 |
| `0011100000111000` | 8 | 170.37138 | 175.75126 | 173.08222 | 919.313 |
| `3010100233132320` | 16 | 183.54717 | 180.78400 | 182.17082 | 1,023.039 |
| `0010100033101010` | 16 | 172.17809 | 173.55839 | 172.86962 | 787.460 |
| `0011100033101000` | 16 | 172.12879 | 173.59715 | **172.86453** | 787.460 |

A sparse search can get the sign wrong. The 16-sample winner increased midpoint error by 5.2335%. The 32-sample winner reduced it by 0.1395%. The 64-, 128- and 256-sample searches all selected the final row.

The [matched checks](../reports/angular-resolution.json) cover 57,344 signed readings at the search angles. The local factors and complete gears agreed on every interpolated value. At the same angles, switching from interpolation to bisection moved individual errors by at most 0.062 pN nm. It changed the pooled RMS of each of the seven designs by less than 0.0003 pN nm at the finest resolution. The reversal for the early design came from sampling different positions.

### Does it help in both directions?

**No.** The final irregular drawing did worse for positive loads and better for negative ones at all three magnitudes. Below, positive numbers mean higher RMS error than the uniform design on the same midpoint grid. The last column is a follow-up calculation using the measured sums of squared error.

| Absolute output torque, pN nm | Positive | Negative | Equally weighted | Positive share at break-even |
| ---: | ---: | ---: | ---: | ---: |
| 750 | +0.8363% | −1.0354% | −0.1176% | 56.27% |
| 925 | +0.7753% | −1.0206% | −0.1424% | 57.91% |
| 1,100 | +0.7211% | −1.0175% | −0.1691% | 59.69% |

For example, with 60% of the trials at +925 and 40% at −925, the **uniform gear** has the lower pooled error. Let $P$ and $N$ be the changes in squared error summed separately for positive and negative torque. Each sign has the same number of angles. The positive share that gives equality is $-N/(P-N)$. The two values are in `results.pairs.256.odd.signed` of the report under `squared_ticks_change`.

All seven designs held all six signed loads at all 8,192 positions. The Spark reproduced all 344,064 refined readings with the batch size halved and order reversed within each block. See the [receipt](../reports/angle-validation.json) and [readings](../reports/angle-validation.json.gz). These checks use a single rigid mounting at rest. They cannot establish an advantage in useful work while turning.

[Reversible Teeth](reversible-teeth.md#which-teeth-survived-the-two-directions) uses all four billion possibilities to look for a pattern that can reduce error in both directions separately.
