# Can a second split take the pair below 121,900 Da?

One wheel in [Split Paths](split-paths.md#which-wheel-bent-and-recovered-in-every-direction) passed eight signed tests at 1,070 pN nm and kept all 32 starts on the [chosen shafts](split-paths.md#the-repaired-start). It weighs 121,984.124 Da with the driving gear. Under one of the loads, a further twist of 0.253 millidegrees would put it outside the permitted range.

Can we change the load paths inside that part, shave off another 86 to 170 Da and keep both properties? This is a small target, **0.071% to 0.140%** of the starting mass. The [new comparison](../configs/second-split.json) tests a design selected by the [Eight Signs](eight-signs.md) self-play models against the best prediction from an elastic calculation. Every competitor has access to the same proposed drawings within each mass.

## What can change?

Start with `split-e5fe5d9e31f1`. Leave the teeth, hub and driver alone. Remove two separate chains of carbon from the exposed surface of the supports and restore one connection in a gap. A gap shorter than the two deleted chains saves carbon. The new structure takes two fewer hydrogens to cap the open bonds. Rebuild the geometry and require that the three moves can be undone on the new surface.

| Fewer carbons than the parent | Pair mass in Da | Proposed edits | Passed geometry |
| ---: | ---: | ---: | ---: |
| 7 | 121,898.031 | 726 | 404 |
| 10 | 121,861.998 | 1,443 | 899 |
| 14 | 121,813.954 | 1,395 | 940 |

We counted these proposals before registering the comparison. The geometry check rejected 1,321 for shifting the center by more than 0.05 Å. It found 2,243 reversible drawings. The counts use no angular predictions, model answers or measurements on the new shapes. All surviving wheels have 3,502 hydrogen atoms on the follower. Their parent had 3,504.

## Evolve the supports at fixed mass

Solve a spring network on each admissible wheel. For each of four diameters divide the parent's stiffness by the new stiffness. Multiply each measured parental angle at that diameter by the ratio. Rank designs by the smallest predicted distance from either limit of the 20–40 millidegree band, over both signs on all four diameters. A value outside the band gives a negative margin. Round to 10⁻⁸ millidegrees and break ties by the carbon hash in ascending order.

Continue for up to 16 generations per mass. In each generation, take four parents from the preceding round. Prefer four distinct first-round ancestors to avoid filling every slot with siblings. Take one more by rank if the distinct families run out, until four are chosen or there are no more solved drawings. Recompute the exposed surface and exchange one chain for another of the same length. This keeps the new mass.

Within each family rank the available moves by a [local relaxation out to ten bonds](evolving-paths.md#why-relax-the-neighboring-atoms). Take one valid new child per parent in turn until 24 have been tried. Exclude previously visited geometries and keep failed solves in the count. Across three budgets the limit is 3,395 full spring solves per traversal. Run a second traversal in reverse order.

## How to nominate a drawing

At each mass keep up to 16 distinct finalists with the best predicted margins across all generations. Their estimates must fit the signed-angle prompts. GPT-OSS sees the mass, nominal torque and eight predicted twists. It has no measurements on their elastic response under the atomic force field.

- **Initial** takes the best spring estimate before the equal-mass exchanges.
- **Spring** takes the highest-ranked finalist.
- **Original GPT-OSS, supervised, fixed opponent and self-play** each choose a finalist by its lowest predicted probability of passing across the eight signed loads. Prefer higher values, then the greater sum of the eight probabilities, then the spring ranking.

Use the published probability precision of eleven decimal places. Freeze the choices before loading any candidate. Give repeated nominations separate credit, and use one force calculation per distinct drawing and sign in each traversal. Keep all failed releases and unresolved loads in the denominator.

## What qualifies?

The primary question asks whether **any self-play choice** passes all eight signed loads at 1,070 pN nm, including recovery after unloading. Compare each method at the same mass. These methods select among structurally optimized designs. Three mass levels derived from a single wheel cannot measure general performance on arbitrary structures.

A separate test takes the lightest complete static pass from the six methods, breaking ties by best measured worst angular margin and then carbon hash. If none passes, the [selection rule](../configs/second-split.json) takes a diagnostic candidate. Try only this one wheel in motion. Keep the original [Split Drive](split-paths.md#does-the-split-wheel-still-turn-under-feedback) geometry, motor, supply and three intervals. To meet both requirements the **same drawing** must keep all eight static passes and all 32 starts at both integration steps. Static tests allow atomic relaxation. Motion assumes rigid gears.

## Check the design search

In the research checkout, run the [search](../scripts/workshop/second_split.py) with the [single-thread settings](split-paths.md#rebuild-the-search). To start from scratch create the menus with `menus`, then use the printed SHA-256 for `MENUS`. Each completed generation can be resumed. Use fresh output paths for `record`.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=scripts/workshop/second_split.py
python "$run" confirm --menus "$MENUS"
for mode in measure repeat record verify
do
    python "$run" "$mode" --menus "$MENUS" || exit 1
done
```

Use `check --menus "$MENUS" --search "$SEARCH"` on the published search report, with its SHA-256 as `SEARCH`. The [reader](../src/atompile/second_split.py) recovers the carbon sets, ancestry, spring rankings and finalist nominations without repeating the full spring calculations.

### What survived the balance check?

Both traversals reproduced the [same menus](../reports/second-split-menus.json). A separate reconstruction of all 2,243 accepted layouts found 2,243 distinct sets of retained carbons. Undoing each edit recovered the original gear exactly. At the lightest mass every surviving edit removes two chains of eight carbons each and fills a two-carbon gap. There are 940 ways to make that change.

Use `MENUS=a1314d64539f944c2052bdf7d4846abad4cd13f4a61b5acd682d3ffce18f32b0` for this set.

### Which springs looked promising?

Both traversal orders reproduced all 3,395 distinct proposals and spring solutions. The best initial proposal at each mass was outside the allowed band. After the equal-mass exchanges, only the **seven-carbon reduction** had a positive spring margin. Here a positive value estimates how much room we have to the nearest angular limit in millidegrees. A negative value measures the predicted miss.

| Fewer carbons | Solves | Best initial margin | Best final margin | Generation of best | Finalists’ distinct ancestors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 788 | −0.198206 | +0.285595 | 1 | 2 |
| 10 | 1,283 | −0.133927 | −0.087748 | 16 | 4 |
| 14 | 1,324 | −0.657691 | −0.520235 | 2 | 2 |

All 16 finalists in the first group had positive spring margins. In each group, the best drawing's limiting direction was `26+`. The best predicted twists there were 39.714405, 40.087748 and 40.520235 millidegrees respectively, with a 40 millidegree ceiling. These estimates use the parent's angles. They leave open whether the new structures can sustain the load and recover.

The [search report](../reports/second-split-search.json) contains 48 finalists plus one distinct initial nominee. Use `SEARCH=df71cd577b0d2472dbcfa4c582c076f7e983d828c53b6a4ac98781329d3619ed` with the [complete search](../reports/second-split-search.json.gz).

## Check the model choices

The [voting code](../src/atompile/second_ballot.py) reuses the GPT-OSS-120B sign forecaster and all 18 frozen adapters. Each mass level contributes at most 16 candidates. Record which distinct drawings produce identical prompt inputs after rounding. Show the four sign orders once per distinct input. Historical controls complete a batch of 64 inputs, or 256 contexts after changing the order.

To check [sensitivity to grouping](first-miss.md#why-preserve-the-groups), also run the complete original group of 96 historical inputs. Require the same token IDs and activations for every repeated control. Save both sets of scores and report any differences. Every new prediction has to agree with its second traversal. The comparison uses exactly the new scores from the mixed batch and requires a perfect replay of the 96 controls in their original groups.

Use the [CUDA environment](../AGENTS.md#checks), the published Eight Signs weights arranged as for [Evolving Paths](evolving-paths.md#reproduce-the-nominations) and an unused folder for `READOUTS`. On a new run, register the prompts with `questions` and `--search "$SEARCH"` before requesting predictions. Use the printed digest as `PLAN`. Run `record` once before `verify` for fresh results. Use the SHA-256 of `second-ballot.json` as `PICKS`.

```sh
tool=scripts/workshop/second_ballot.py
python "$tool" confirm --search "$SEARCH" --checkpoints "$CHECKPOINTS" --plan "$PLAN"
for phase in predict repeat
do
    python "$tool" "$phase" --checkpoints "$CHECKPOINTS" --models "$MODELS" --output "$READOUTS" --plan "$PLAN" || exit 1
done
python "$tool" verify --plan "$PLAN" --output "$READOUTS"
python "$tool" check --plan "$PLAN" --picks "$PICKS"
```

The last command uses the public reports alone. It recomputes the signed forecasts, the nomination order at each mass and the comparison between the two control groups.

The [prompt record](../reports/second-ballot-prompts.json) retains 48 distinct rounded inputs and adds 16 historical controls. All 256 contexts and 65,280 nonpadding tokens repeated on the Spark. Use `PLAN=4e3cd279ebd294500ff33513bbd02bee9220266f0e3c0e4b69e5a573fb28a221`. The historical batch of 96 is a separate replay.

### What did the model choose?

The [six methods](../reports/second-ballot.json) nominated 13 distinct wheels for 104 signed tests. **Self-play and the fixed opponent agreed on all three.** At two of the three masses they chose a different structure from the spring calculation. The model sees the predicted twists and mass, so its choice can depend on how the angles vary across the entire wheel.

| Fewer carbons | Self-play choice | Spring rank of this choice | Lowest self-play forecast | Lowest forecast for the spring leader |
| ---: | --- | ---: | ---: | ---: |
| 7 | `second-bd966c50cfc4` | 5 of 16 | 57.80% | 53.90% |
| 10 | `second-73a70b35822a` | 1 of 16 | 46.82% | 46.82% |
| 14 | `second-262714959e6f` | 2 of 16 | 35.47% | 34.07% |

The smallest forecast in each column was for direction `26+`. The percentages refer to that one signed test. They do not give the probability that an entire wheel will pass.

On the Spark, both traversals agreed on all 77,824 mixed-group logits. The [control check](../reports/second-ballot-controls.json) also reproduced all 116,736 logits in the original group. All 19,456 scores for the 16 shared controls agreed when grouped with the finalists. Use `PICKS=232754698d955ba68325d775363414ed7957c30d06cc85f72698715d26b2138d`.

## Test each signed load and release

The [static runner](../scripts/workshop/second_loads.py) replays the shortlist and ballots, rebuilds every nominated specimen and checks its atom counts, exterior, surface, spring constants and center. For each distinct wheel it starts from a state with no load. Apply each signed torque separately, then release it. A complete traversal has 17 states per wheel. Repeat in reverse order. Repeated nominations count in the method comparisons. The prediction error counts each resolved angle once.

Use the [Split Paths force environment](split-paths.md#recheck-the-signed-loads), the same shared LAMMPS library and an empty `TRIALS` folder. The final `check` reconstructs all static grades from the published records without running the force calculations again.

```sh
tool=scripts/workshop/second_loads.py
for phase in inputs measure repeat verify
do
    python "$tool" "$phase" --root "$TRIALS" --questions "$PLAN" --picks "$PICKS" --library "$LIBRARY" --workers 4 || exit 1
done
python "$tool" check --questions "$PLAN" --picks "$PICKS"
```

For a new study, run `record` before `verify` in a checkout without the two output files. Keep the original reports for comparison. The static digest is the SHA-256 of `reports/second-split.json`. The [grader](../src/atompile/second_loads.py) records a separate pass count per method and mass, including any nominations that coincide.

### What stopped the lighter gears?

**All 13 wheels bent too far across contacts 2 and 6 in both directions.** The smallest angles on that diameter were 40.08718 and 40.06280 millidegrees. Both exceed the 40 millidegree limit. None of the three self-play choices or ten other nominees met all eight static requirements.

| Method | Minus 7 C | Minus 10 C | Minus 14 C | Signed passes / 24 |
| --- | ---: | ---: | ---: | ---: |
| Best initial spring | 6 | 6 | 6 | 18 |
| Best evolved spring | 6 | 3 | 6 | 15 |
| GPT-OSS frozen | 6 | 6 | 5 | 17 |
| Supervised | 6 | 6 | 6 | 18 |
| Fixed opponent | 6 | 3 | 6 | 15 |
| Self-play | 6 | 3 | 6 | 15 |

Each cell counts passing signs out of eight. The methods shared some wheels. The spring winner and self-play matched on the middle mass and chose different drawings at the other two. They earned exactly the same pass counts at each mass. The [104 unique signed trials](../reports/second-split.json) produced 74 passes, 25 excessive angles with successful return, and five failed returns. One of those five also exceeded the limit on diameter 26. We count it once, as a return failure. The mean absolute error of the spring estimates was 0.882 millidegrees.

The middle-mass spring winner after evolution, `second-73a70b35822a`, missed recovery for all four positive loads. The best *initial* spring choice at that mass, `second-09572b9533b3`, returned on every release and missed only the two angle limits above. It weighs 121,861.998 Da with the driving gear and is closest to the angle target among those tied on pass, return and convergence counts. The rule sends it to the motor as a **diagnostic**. Even a perfect drive result would leave it outside the original specification.

The Spark repeated all 221 states, including 13 unloaded references, in the opposite order. An independent check of the [force records](../reports/second-split.json.gz) reproduced the grades, mass and choice. The digest for `FORCES` is `0a8fc7a87b74c0c1d29ee1b1a43854056795bb0439a0df4c116973241e49576c`.

[Two Atoms](two-atoms.md) takes the closest miss into a new repair study and tests all 31 ways to restore a two-carbon connection.

## Drive one candidate

The [drive test](../scripts/workshop/second_drive.py) checks the force archive, reconstructs the parent’s measurements from [Split Drive](../reports/split-drive.json.gz) and changes only the follower. It keeps the shaft spacing of 80.5 Å, axial offset of −5.75 Å and the same 535 pN nm motor and 1,070 pN nm brake. Feedback acts every 2 ps during the first 84 ps, with a supply limit of 80 eV per interval. It tests 16 positions in both directions. At each start it runs three 672 ps intervals, with 5 fs steps and separately with 1.25 fs steps. Repeat the simulations in reverse order.

Count zero work for a start that misses any requirement on either grid. Otherwise take the lower of the two average brake work measurements. Average those scores across 32 starts, then divide each pair’s score by its own mass in kDa. A smaller gear can improve this number even if the work delivered to the brake stays flat. Show both quantities.

Set `FORCES` to the new static digest, `MOTION` to an unused folder and `REFERENCE` to `5a768e13af1a00bdf08626dac6db5ca571251a9ebc299b06b4051c265f75f182`. The [grading code](../src/atompile/second_drive.py) requires that the control still passes the eight load and 32 motion checks.

```sh
drive=scripts/workshop/second_drive.py
python scripts/workshop/light_drive.py control --root "$MOTION" --workers 2
for phase in inputs measure repeat verify
do
    python "$drive" "$phase" --root "$MOTION" --workers 2 --source "$FORCES" --reference "$REFERENCE" || exit 1
done
python "$drive" check --source "$FORCES" --reference "$REFERENCE" --sha256 "$DRIVE"
```

On published data run the last command alone with the SHA-256 of `reports/second-drive.json` as `DRIVE`. To record a fresh result, use empty output paths and run `record` before `verify`.

### Did it keep the 32 starts?

**Yes.** The 121,861.998 Da candidate and the 121,984.124 Da parent each passed all 32 starts on both grids. The lighter wheel still exceeded the static limit in two directions. The rigid drive test holds its shape fixed. It cannot reveal the same bending measured in the atomistic load test.

| Quantity | Split Paths parent | Second Split candidate |
| --- | ---: | ---: |
| Signed loads passed | 8 / 8 | 6 / 8 |
| Forward and reverse starts | 32 / 32 | 32 / 32 |
| Mean brake work per interval, eV | 38.200983 | 38.160210 |
| Mean work per interval divided by pair mass, eV/kDa | 0.313164 | 0.313143 |
| Mean torque, pN nm | 984.046 | 983.004 |

The light gear delivered more brake work on 13 of 32 starts. Its lowest late speed came in [the same start that the parent had repaired](split-paths.md#the-repaired-start), forward from rest at position 1. During the second half of interval three it reached 90.5121% of target at 5 fs and 90.6700% at 1.25 fs. The parent reached about 92.62% at both steps. The required minimum was 90%.

This candidate saved 122.126 Da, or 0.1001% of the mass. It delivered 0.1067% less work per interval. The mass saving almost cancels the work loss. Dividing work by mass gives a change of −0.0066% in this particular test. We saw no performance gain here.

The Spark ran 64,512,000 steps and repeated them in reverse trial order. A separate calculation checked each of the 192 intervals in the [new trajectories](../reports/second-drive.json.gz) and 192 in the [parent’s trajectories](../reports/split-drive.json.gz). It reproduced [the comparison](../reports/second-drive.json). The digest for `DRIVE` is `0e9c816d43eaf76d5c798225ec6b2b4852baebd2683599a057f60a49025d1662`.

## Recover a second split

Use [Second Gears on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/second-gears) with the [reader](../src/atompile/second_gears.py). The checked manifest SHA-256 is [`edc22a03e17419da485115105cd5a8161d45750753b511009a223a4352b0d8f2`](https://huggingface.co/datasets/nicktitterton/atompile/blob/297a2d2892ea97f1eb9f18353cbfb382b4223e24/manifest.json).

The [geometry audit](../reports/second-gears-geometry.json) compared all 3,395 distinct wheels with the original simulator builder, once in each order. Atomic numbers, coordinates, bonds, cap counts, center shifts and fingerprints agreed. Across the follower drawings this covers 34,218,668 atom records and 50,603,401 bonds. To repeat the audit in a source checkout, use `python scripts/workshop/pack_second_gears.py geometry --search "$SEARCH" --verify`.

The first five geometry tables recover all the atoms and bonds. The wheels index gives a fingerprint for each rebuilt follower. You can use these tables without reading any load results.

Read the geometry tables with NumPy and PyArrow. Use the project environment in a source checkout.

```sh
export PYTHONPATH=src
python scripts/download_tables.py second-gears --limit-mb 16 \
  --table rotors geometry --table cuts geometry --table paths geometry \
  --table parents geometry --table edits geometry --table wheels geometry
```

```python
from atompile import second_gears as gears

db = gears.evidence("artifacts/tables/second-gears")
lab = gears.library(db)
row = max(gears.joined.rows(db, "wheels", "geometry"),
          key=lambda r: (r["loss"], r["generation"], r["carbon_sha256"]))
key = row["root"], row["loss"], row["carbon_sha256"]
path = lab.trace(*key)
print(len(path), path[0]["remove"], path[0]["fill"])
driver, wheel = lab.build(*key)
assert wheel.signature() == row["follower_sha256"]
print(len(wheel.numbers), len(wheel.bonds), wheel.xyz[0])
```

This example takes a late descendant at the lightest mass. Every path starts from `split-e5fe5d9e31f1`. The first entry contains two cuts and one replacement. Each later entry removes and restores one chain. All indices refer to the same stock follower. Use `wheel.numbers` for atomic numbers, `wheel.xyz` for coordinates in Å and `wheel.bonds` for pairs of zero-based atom indices.

The [package script](../scripts/workshop/pack_second_gears.py) also compares both reconstructions directly. After the geometry report is available, run `python scripts/workshop/pack_second_gears.py geometry --search "$SEARCH" --verify` to check every atom and bond against the original builder.

### Follow a nomination

Each published case carries eight rounded angles in microdegrees. The forecast table gives the predicted probability of passing at each sign. These are estimates from GPT-OSS-120B and its adapters. Several wheels can produce the same rounded input, and several methods can select the same wheel. Only the selected wheels have load tests. Gaps in that coverage cannot be counted as failures or successes.

```sh
python scripts/download_experiments.py second-gears
```

```python
from atompile import second_gears as gears

db = gears.evidence()
rows = gears.joined.rows
tickets = list(rows(db, "tickets", "search"))
for vote in tickets:
    if vote["method"] != "league":
        continue
    name = vote["drawing"]
    trials = [x for x in rows(db, "loads", "middle") if x["gear"] == name]
    print(vote["loss"], name, sum(x["passed"] for x in trials), len(trials))

print(gears.replay(db))
```

The [offline replay](../src/atompile/second_replay.py) restores the search, the model predictions from the saved digit scores, the six nominations per mass, the load tests and the two drives. It runs without model weights or new force calculations. The full download includes outcomes. Keep this entire family together if you split a corpus for evaluation.

## Inspect the lighter wheels

[The gallery](../site/README.md#how-light-can-it-go) opens at the single driving candidate. Follow a route through the changing carbon supports. The download includes all 3,395 proposals, 48 model candidates and 13 distinct nominated wheels. You can save each drawing as an image, XYZ coordinates or JSON with bond indices, its history and available measurements.

## Put two atoms back

Filling a single gap on the lightest selected parent left all 31 repairs above the twist limit in both directions on diameter 2–6. [Moving a chain and adding two carbons](two-atoms.md#did-a-two-carbon-repair-work) came within 0.03235 millidegrees of the limit on the last failed load.
