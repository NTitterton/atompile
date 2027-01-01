# Can a rule for one repair choose the whole gear?

The [previous motion search](indexed-motion.md#did-the-irregular-teeth-help) found the pattern `2121011122020131`. It passed 118 of 128 starts. The follower has 16 teeth, each with four possible cuts. Can we do better by looking at **all 4,294,967,296 patterns** through a fitted estimate, then simulating a small number of promising designs?

The [protocol](../configs/cut-order.json) gives the same screen budget to three methods. Only the finalist from the nearest-pair rule can win the primary comparison. A win needs at least **119 direct passes** on this installation. Check torque on the starts that both machines pass. Getting more starts and delivering more torque are separate outcomes.

## Fit once on single edits

Use the [original 512 training drawings](neighbor-repairs.md#what-the-training-data-suggested). Each has 48 one-tooth changes. The target was the signed change in the number of passing starts with a 20 fs step. The [frozen coefficients](../reports/tooth-neighbors.json) give a score for a whole drawing. Subtracting the two scores gives the estimated effect of an edit. There is no intercept. Only score differences have a meaning in units of estimated launches.

1. **Local pairs** use 336 coefficients. Each tooth has its own terms and interactions with the next two teeth clockwise.
2. **Single teeth** use 48 coefficients from the same training examples and penalty, with no interactions.
3. **Random** draws 32 independent bits at a time from the Python random generator seeded with 260104281. Read the two-bit cuts from the most significant end.

The rules use none of the new alternative measurements from [Neighbor Repairs](neighbor-repairs.md). No language model proposes or grades a shape here. These methods test the part of the repair policy we can evaluate over a complete gear. Ranking a whole drawing extrapolates beyond the one-edit task used for fitting.

## Close the ring

Assign a contribution to each consecutive triple `a b c`. Count the main effect at `a` and its two outgoing pairs `a b` and `a c`. The 16 contributions give the exact integer score, including the final two triples crossing the seam.

When a partial drawing starts with `x y` and ends in `a b`, appending `c` completes one triple. The best possible score still to come depends only on the prefix length, `x y` and `a b`. Try all four values of `c`, add the value of the new triple to the best continuation with `b c` at the end, and keep the maximum. At length 16 the remaining terms are `a b x` and `b x y`. This is a small dynamic program with exact integer arithmetic.

The [iterator](../src/atompile/cut_order.py) keeps disjoint prefixes ordered by the best score any completion can achieve. Extend the leading prefix, or emit it if complete. Break ties by the smaller base-four word. For disjoint prefixes every extension of the earlier prefix precedes every extension of the later one in lexical order. This lets us stop once we have enough eligible candidates. It proves the ordering for the fitted rule. A higher score still needs to survive simulation.

The [tests](../tests/test_cut_order.py) compare every position in the ordered list against exhaustive search on four-, five- and six-tooth rings. They cover ties, terms that cross the seam, and agreement with the original feature matrix and all 48 changes on sample drawings.

## Use equal simulation budgets

Reject the 17,619 unbalanced patterns from the earlier center-shift screen. Exclude rotations of the 6,656 previous motion-search drawings and every trial associated with the original 656 and new 512 repair questions, including all their one-tooth variants. The original 16 examples came from the first search and overlap that list. Accept one orientation per remaining rotation class within each method. Keep the orientation actually proposed. The three methods are allowed to select the same word. In that case require identical measurements.

- Take the first 2,048 eligible patterns from each method. Test all 128 starts with the [20 fs estimate](indexed-motion.md#check-the-estimator-on-real-starts) on the half-resolution contact grid.
- For each method, take the best 64 to the full grid. Rebuild their complete atomic moments of inertia. Test the same starts at 5 fs and 1.25 fs. Require each start to pass **both**.
- Rank by the number passing. When tied, use the sum of the two counts, passes with extra margin, passes at every step tried, passes under steady torque, reverse starts from rest under torque and finally the smaller word. At 20 fs there is just one set of masks. The [ordering](../src/atompile/motion_search.py) is the same as in the earlier search.
- Publish all three finalists. Also take the first eligible local proposal before any motion screening. If it did not reach the top 64, record that its fine estimates are absent. If two proposals coincide, simulate that word once in the final comparison.

The [direct experiment](../src/nanollm/workshop/cut_finals.py) uses a fixed 115,570.736 Da pair at 81.5 Å shaft spacing and −5.75 Å axial offset. The nominal output brake torque is 925 pN nm. Use 16 starts around the circumference, speed and torque control, forward and reverse, moving and from rest. Match earlier results by opening, drive, initial speed and direction at both step sizes. Report the mean torque at each resolution on shared passes. Also average the lower of each start’s two torque values. List the starts gained and lost against the irregular reference and the repeated cut.

Repeat all 835,584 screening launches in reverse group order within each stage. Rebuild contacts at each step of the direct integrations and repeat those groups in reverse. All runs use the same DGX Spark. The short tests use rigid rotors. They cannot establish lifetime, performance under bending, or robustness across installations.

## Which drawings did the rules favor?

The [candidate lists](../reports/cut-candidates.json) contain 6,144 different rotation classes. None overlaps the 63,095 classes in the exclusion set of 63,670 earlier words. Three of the first 2,051 local proposals had already appeared. No other filter rejected a proposal in these lists.

| Method | First eligible pattern | Cuts shared by all 2,048 | Mean changes from first |
| --- | --- | --- | ---: |
| Local pairs | `3322111133101233` | Teeth 0 and 1 use cut 3 | 4.94 |
| Single teeth | `3222113003220231` | Teeth 2 and 3 use cut 2, tooth 14 uses cut 3 | 4.36 |
| Random | `1130011232012211` | None | 11.96 |

Count tooth positions from zero, going from left to right. Take the mean number of unequal digits compared with the first pattern, including the first pattern itself. The two fitted methods concentrate the same number of simulations on much narrower sets of shapes. These initial rankings contain no evidence that the new drawings will work.

The [follow-up at five loads](cut-loads.md) reuses the same finalists. A strong launch result at 925 pN nm can still hide failures elsewhere.

## Which patterns reached the direct test?

Of the 2,048 patterns from nearby pairs, **321 reached 118 starts** on the first screen. The same budget for single teeth produced eight. None of the random patterns reached 118. Each method advanced 64 drawings, keeping only starts that worked at both smaller steps when making the final selection.

| Method | Mean passes at 20 fs | First screen rank of finalist | Finalist | Passed both smaller steps | Passed all three |
| --- | ---: | ---: | --- | ---: | ---: |
| Local pairs | 116.20 | 2 | `3322010133222233` | **119** | **119** |
| Single teeth | 112.97 | 11 | `3322111000220231` | 118 | 117 |
| Random | 105.41 | 5 | `2020011220100031` | 116 | 114 |

The finalist for local pairs was the only one of the 192 refined patterns to reach 119. It stood **1,728th** in the fitted ranking of all patterns and 1,725th after exclusions. The very top eligible choice, `3322111133101233`, passed 116 at 20 fs and missed the shortlist. We keep it as a fourth entrant in direct integration. Its finer estimates are absent by design.

All 835,584 estimated starts matched in the reverse traversal. The [selection](../reports/cut-order.json) and [screening records](../reports/cut-order.json.gz) fix these four patterns. The earlier result of 118 was measured directly. The direct check uses the same test.

## Did the extra start survive?

**Yes.** The [direct integrations](../reports/cut-finals.json) gave `3322010133222233` the same 119 successes as all three estimates. The earlier irregular gear passed 118, the repeating cut 111. Every finalist passed all 64 starts with prescribed speed. The difference came from the other 64, where the motor applied steady torque.

| Pattern | From rest forward | Moving forward | From rest reverse | Moving reverse | Both drives, of 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local pairs | 16 | 16 | 7 | 16 | **119** |
| Earlier irregular gear | 12 | 15 | **11** | 16 | 118 |
| Single teeth | 14 | 16 | 8 | 16 | 118 |
| Random | 12 | 15 | 9 | 16 | 116 |
| First eligible local proposal | 13 | 16 | 7 | 16 | 116 |

The new pattern recovered forward starts from rest at openings 3, 5, 14 and 15, and the moving forward start at 4. It gave up reverse starts from rest at 3, 7, 14 and 15. For a device that must start from rest in reverse, the **previous** drawing worked at four more openings. In the nine remaining failures of the new gear, eight violated the clearance limit and seven exceeded the shaft load limit. Some did both.

On the 114 shared successes, mean brake torque rose from 880.83 to **882.57 pN nm** at 1.25 fs. At 5 fs it rose from 881.01 to 882.76. Taking the lower value for each start gave a gain of 1.84 pN nm. Against the repeating cut, this pattern kept every pass and added eight. Over those 111 shared starts it delivered **1.51 pN nm less** than the repeating cut at 1.25 fs. The two comparisons use different starts.

The [full records](../reports/cut-finals.json.gz) include 1,024 launches and a separate repeat. Reversing the run order reproduced all outcomes over 346,752,000 integration steps per pass. The fitted rule alone picked a 116. The motion screen mattered, and the comparison with one random sample cannot tell us how often each method would win on a different installation.

The follow-up [Cold Ring](cold-ring.md) separates launches under torque from rest and asks whether inherited cuts can recover another one.

## Reproduce the search

Start with [the native libraries](../AGENTS.md#checks) and [indexed fields](indexed-motion.md#rebuild-the-fields). Keep a fresh directory in `RUNS` separate from `FIELD`. In a checkout containing the saved lists and results use the following commands. Verify the Git revision before computing local digests.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
rank=scripts/workshop/cut_order.py
test_gears=scripts/workshop/cut_finals.py
rank_digest() { python -c 'from pathlib import Path; import sys; from atompile.fetch import digest; print(digest(Path(sys.argv[1])))' "$1"; }
python "$rank" validate
plan=$(rank_digest reports/cut-candidates.json)
for phase in measure repeat verify check
do
    python "$rank" "$phase" --plan "$plan" --root "$RUNS/screen" --fields "$FIELD" --workers 4
done
selection=$(rank_digest reports/cut-order.json)
for phase in measure repeat verify check
do
    python "$test_gears" "$phase" --selection "$selection" --root "$RUNS/direct" --workers 4
done
```

For fresh results in a checkout without the corresponding outputs, use `draw` before `validate` and `record` before each `verify`. Save and publish the two lists before the next measurement starts. A replay from saved reports can use just `validate` and the two `check` commands with their digests. Each row of the candidate list contains the drawing, the integer estimate at scale 10⁸ (null for random proposals) and its one-based position before filtering.
