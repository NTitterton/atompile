# Can the designer make a whole rim in eight moves?

The [Two Cuts designer](brake-players.md) fills two holes on a carbon gear. What if we let it do this eight times, once for every pair in a partition of the 16 teeth? By the last turn the designer has chosen the shape at **every tooth**. It may also have chosen to keep some of the original teeth.

The [protocol](../configs/eight-moves.json) uses frozen policies. We fixed the test while the three-seed training run on 1,920 practice drawings was underway, before its test decisions or any outcomes on these new drawings. Each method begins with the same 120 random wheels. No one sees a start grade, work measurement or simulator response between decisions.

## One round

1. Cover two sites with X and Y in ascending order. Give the designer the other 14 cuts.
2. The designer chooses an ordered pair of digits, each from 0 to 3. Install both choices. A choice can match the previous cut.
3. Cover the next pair of sites. Continue until all eight pairs have been filled.

For example, one partition covers sites 0 and 15, then 1 and 14, 2 and 13, and so on through 7 and 8. To make the other 14 partitions advance the first 15 site numbers around a circle, leaving 15 fixed. For each partition, assign one fresh wheel to each of the eight possible cyclic starting points. At turn six, just like at every other turn, **every one of the 120 possible pairs appears exactly once**. This keeps the order of the choices from favoring one pair.

Each initial wheel must be new, even up to rotation. We check all 16 answers to each of its eight questions on the unmodified rim. This covers 121 distinct possible wheels including the original. Reject a family on a balance violation, a historical rotation, a collision with an accepted family, a repeated rotation class among distinct wheels or any completion with at least 14 zeros. The history includes all the Two Cuts drawings and all completions in [Opposite Teeth](opposite-teeth.md).

Later choices can bring the designer back to familiar patterns. Keep them. We will report how often the paths repeat or return to the historical collection. A drawing that fails balance gets zero and still goes to the next turn. No player can replace a poor choice after checking it.

## What to compare

| Player | What it sees and how it chooses |
| --- | --- |
| Self-play | Current drawing. Average the three GPT-OSS-120B designer policies trained against changing inspectors. |
| Local | Current drawing. Count the 16 overlapping triples of neighboring cuts, including the seam, using the coefficients from the practice games. Take the highest predicted score. |
| Supervised | Same inputs and prompt as self-play, using the three adapters saved after supervision. |
| Fixed | Same as supervised followed by four more passes against fixed opponents. |
| Base | Same prompt using the unmodified GPT-OSS-120B model. |
| Simultaneous | Same designers as self-play. Make each decision on the **original** wheel and assemble all eight answers. This measures how much it helps to see the earlier decisions. |
| Position | Best practice answer for each pair of sites, ignoring the other cuts. |
| Constant | Best practice answer across all pairs, `00`. This produces the repeating wheel. |

Also score the initial wheels. The eight methods make 7,680 decisions altogether. The five model methods share the same first group of 120 questions. The remaining seven turns require five groups each. For each of the 36 groups keep the original 120-row order, including the eight-row last batch. Verify all 4,320 model inputs in a second traversal with the policy and adapter order reversed within turns. The order of moves within a path stays fixed.

## What counts as success?

Compare each terminal wheel at 5 and 1.25 fs with the [same gears, brake and mount](five-brake-design.md#choose-two-teeth). Give a start credit only if it passes all five loads on **both** grids. Use the [joint work score](fine-cuts.md) with all 128 starts, including misses. The main number is the self-play score minus the local score averaged across 120 starting wheels.

To call it a win the mean gain over the local rule and the low end of a paired 95% sensitivity interval must both be positive. The average self-play score must also improve over the original wheels. Draw 20,000 samples. Within each partition draw eight starting drawings with replacement, keeping each drawing’s answers together. Sort the 20,000 means and take numbers 500 and 19,501, counting from one. This check describes dependence on these starting drawings and their edit schedules. Several schedules could give the same final wheel.

Publish the full paths before running the simulations. Use the 20 fs screen at every turn to see where gains or losses occur. Keep this separate from the two finer estimates on the initial and final wheels. Score each distinct drawing once in each traversal of a grid. Reuse that exact observation when the drawing repeats. Rotating it can change the opening and requires a separate run.

## Let each method search among its own designs

The engineering comparison comes **after** the blind test. For self-play and Local separately, choose among the 120 terminal drawings using their measured outcomes. Prefer more starts passing all ten fine trials, then greater joint credit, then the smaller drawing in digit order. Intermediate drawings cannot enter. Test each distinct nominee twice with direct atomic contact. Apply the [original comparison with Uniform](five-brake-design.md#test-motion-directly), which requires gains in coverage and efficiency. We will report this search separately, with all the earlier design and evaluation calls counted.

## Starting wheels

[The 120 numbered drawings](../reports/eight-drawings.json) and their edit schedules are public. Drawing 0 starts with `3110313201020020`. Its first question is `X11031320102002Y`. If the policy answers `00`, its second question is `0X103132010200Y0`. The simultaneous control sees `3X103132010200Y0` instead.

Of 134 candidate draws, 14 had a neighbor among the 317,521 earlier rotation classes. All 14,520 accepted starting wheels and one-pair alternatives belong to distinct rotation classes. None is in the list of 17,619 disallowed drawings. This separation applies to the starting neighborhoods. Two or more coordinated changes can land anywhere, including on the reference gear.

Regenerate in a fresh checkout with the report absent using `python scripts/workshop/eight_drawings.py draw`. With the report present, run `python scripts/workshop/eight_drawings.py verify` to reproduce it in memory. Both paths check every candidate completion under all 16 rotations.

## Reproduce decisions

The starting report has SHA-256 `09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051`. See [training](brake-players.md) for the optimizer, prompts and adapter layout. Provide the parent of the unmodified GPT-OSS checkpoint, the folder of fitted adapters and a fresh directory for the trajectories. Replace `fit` with the SHA-256 of `reports/brake-fit.json`.

```sh
plan=09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051
for phase in predict repeat record verify
do
    python scripts/workshop/eight_moves.py "$phase" --plan "$plan" --fit "$fit" \
        --models "$players" --checkpoints "$checkpoints" --output "$moves" || exit 1
done
```

The 36 groups each have 120 prompts. A group computes the original model and all nine designer outputs at 16 markers with two digits apiece, even if that turn needs just one policy. The complete trace has 1,382,400 binary32 values. For the base model, subtract the score of 0 from the score of 1 at each marker and apply softmax across the 16 resulting margins. For a fitted designer subtract the base margin before softmax. Average the three policies within a method, round each probability to 12 decimal places and choose the first maximum in the order `00`, `01`, …, `33`.

The second run starts from the same wheels and computes its own edits. It visits the five model methods and all ten sets of weights in reverse order. It starts the last decoder block with rows 112–119, followed by 96–111 and so on. Each batch retains its original members. Both runs must agree on prompts, feature hashes, raw scores and the installed edits. Verification also tokenizes every marker and both next digits again. The [portable reader](../src/atompile/eight_choices.py) can replay decisions from the frozen logits without loading a model.

## Reproduce the blind simulation test

We first replayed the six historical controls in both orders on the Spark. They matched the saved traces on all 3,840 coarse and 7,680 fine launches per traversal. This checks the implementation on the same machine. It does not establish how accurately the simulation represents a physical gear.

Once the decisions are public, set `picks` to the SHA-256 of `reports/eight-moves.json`. Use the indexed motion fields folder and a separate empty work directory. No training or new decision calls occur here.

```sh
for mode in coarse fine
do
    for phase in measure repeat record verify
    do
        python scripts/workshop/eight_fields.py "$mode" "$phase" --picks "$picks" \
            --root "$work" --fields "$fields" --workers 4 || exit 1
    done
done
coarse=$(shasum -a 256 reports/eight-coarse.json | cut -d' ' -f1)
fine=$(shasum -a 256 reports/eight-fields.json | cut -d' ' -f1)
for phase in record verify
do
    python scripts/workshop/eight_results.py "$phase" --picks "$picks" \
        --coarse "$coarse" --fine "$fine" || exit 1
done
```

With archived results present, the `check` phase of `eight_fields.py` uses the choices and public traces. The `check` phase of `eight_results.py` takes `--sha256` of the result report and recomputes the grades.

The logs distinguish all 7,800 coarse scoring requests and 1,080 fine requests from the number of distinct balanced wheels requiring simulations. The history count uses the same exclusion set as the sampling procedure. Each distinct wheel is simulated again even if it occurs in that history. All references to the same wheel on the same grid share one measurement per traversal.

[Scoring code](../src/atompile/eight_results.py) splits the exact difference into credit on starts both rims served, plus gains and losses on the rest. It reports the number of times a win becomes a loss under refinement and keeps ties separate. Use the integer difference over all 120 cases divided by 30,720,000,000 for the mean score gap on the joint test. The resampling implementation uses NumPy `default_rng(270101852)` and integer draws in `[0, 8)` in sample, partition and slot order.

## Reproduce the search after the blind test

Use the published result SHA-256 as `finalists`. The [direct contact runner](../scripts/workshop/eight_finals.py) verifies the result and reconstructs both selections before starting work.

```sh
for phase in measure repeat record verify check
do
    python scripts/workshop/eight_finals.py "$phase" --root "$contact_work" \
        --workers 4 --finalists "$finalists" || exit 1
done
```

A nomination can be any balanced drawing among that player's 120 final choices. If both players pick the same drawing, measure it once per traversal and give both the same result. If a player picks the repeating reference, measure it again and require the old result. If no terminal drawing is balanced for a player, record a failure for that player.

There are 1,280 integrations per distinct selection per traversal. Each of 16 openings has two drives, four starting conditions, five loads and two time steps. The control is the earlier set of 1,280 measurements on Uniform. To beat it a design has to improve the count of robust starts at **each** step and on the intersection of steps, and improve the useful fraction of supplied work on the shared robust starts on **both** grids. We tested the complete selection reader against the repeating gear and an irregular control using their 2,560 archived integrations.

## Try a new policy

[Play one drawing or submit all 120](../examples/benchmark/README.md#eight-moves). The example takes earlier answers and prints the next prompt. It can also ask all eight questions against the unchanged starting wheel. Neither route opens a score file.

## Trace one player’s decisions

The [Rim Replays reader](rim-replays.md#replay-a-wheel) separates the blind schedules from the prompts, raw model scores, paths and motor measurements. Use the 16-digit wheel strings to join repeated appearances of a drawing.

[Third Grid](third-grid.md) will retain both engineering nominations and check them at 1 fs, including every earlier failure.

## Bring another designer

[Submit eight batches](score-rims.md) from a separate player. Use the same starting wheels, answer budget and fine settings as the public comparisons. The new player can submit before the comparison archive is available. Repeated wheels and failed proposals retain their place in the score.

## What did the players build?

The [complete paths](../reports/eight-moves.json) and [raw model scores](../reports/eight-moves.json.gz) were fixed before the new motion tests. The self-play designer changed **1,428 of 1,920 teeth** and produced 120 different wheels, even counting rotations as the same wheel. Letting it see earlier edits changed the final wheel on all 120 drawings compared with selecting the cuts simultaneously. That tells us the two procedures lead to different designs. The motion test determines which are useful.

| Method | Teeth changed | Distinct final wheels | Distinct up to rotation |
| --- | ---: | ---: | ---: |
| Self-play | 1,428 | 120 | 120 |
| Fixed opponent | 1,433 | 120 | 120 |
| Supervised | 1,436 | 120 | 120 |
| Frozen GPT-OSS | 1,428 | 120 | 120 |
| Simultaneous | 1,463 | 120 | 120 |
| Local | 1,342 | 117 | 107 |
| Position | 1,461 | 15 | 15 |
| Constant | 1,448 | 1 | 1 |

The fixed and self-play players agreed on 14 terminal wheels. Across players there were 716 distinct oriented outputs and 6,227 distinct wheels including the initial and intermediate steps. The two GPU traversals matched on all 1,382,400 digit scores for 4,320 inputs. That includes 3,825 distinct prompts. A separate calculation recovered all 7,680 choices and every intermediate wheel.

## Did the changes help along the way?

From each starting wheel to the last, the self-play score improved on **114 of 120 wheels** in the 20 fs screen. A single move could still make a design worse. Of 960 self-play decisions, 555 increased credit, 59 left it unchanged and 346 reduced it. These are comparisons with the drawing just before the change. The player never saw the scores.

| Player | After 2 moves | After 4 | After 6 | After 8 | Successful starts at finish | Wheels improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting wheels | 0.329552 | 0.329552 | 0.329552 | 0.329552 | 8,540 | — |
| Self-play | 0.343974 | 0.357691 | 0.370910 | 0.388901 | 9,460 | 114 |
| Local | 0.345570 | 0.359141 | 0.377625 | 0.390649 | 9,504 | 116 |
| Supervised | 0.341579 | 0.351793 | 0.371290 | 0.382646 | 9,371 | 113 |
| Fixed | 0.344367 | 0.354373 | 0.374904 | 0.387893 | 9,443 | 115 |
| Frozen GPT-OSS | 0.334926 | 0.339361 | 0.345622 | 0.345406 | 8,808 | 82 |
| Simultaneous | 0.343288 | 0.356397 | 0.367352 | 0.380508 | 9,336 | 109 |
| Position | 0.345930 | 0.352469 | 0.372187 | 0.390776 | 9,576 | 114 |
| Constant | 0.345305 | 0.360430 | 0.377555 | 0.390435 | 9,480 | 120 |

Credit averages over 15,360 starts, with failures worth zero. Each successful start must pass five loads. Seeing previous edits gave self-play 124 more successful starts than choosing on the original drawing each time. Always writing `00` improved all 120 wheels and ended 20 starts ahead of self-play. That method produces just one wheel, counted once for each starting drawing. The separate comparison of the finished designs uses two finer simulations.

The [screen](../reports/eight-coarse.json) covers 7,800 requests. All 6,227 distinct oriented wheels were balanced. They represent 6,123 shapes up to rotation. For 141 oriented wheels, including two self-play finishes, a rotation had already occurred in the earlier inventory. We kept them all. Both traversals repeated 3,985,280 launches each. Of 797,056 starts on distinct wheels, 467,634 passed every load. The [compressed records](../reports/eight-coarse.json.gz) contain the five masks and work measurements for each wheel.

## How many starts depend on the step size?

The [fine trials](../reports/eight-fields.json) cover 1,080 requests, including the 120 starting wheels. We measured 836 distinct oriented wheels, or 822 shapes up to rotation. Twelve oriented wheels matched earlier shapes. All were balanced. Each traversal ran 1,070,080 launches and the two traversals agreed. The [measurements](../reports/eight-fields.json.gz) include the individual pass masks for all five brakes.

Across 107,008 distinct starts the totals look similar. All five brakes passed 64,300 times at 5 fs and 64,373 times at 1.25 fs. But **8,667 starts changed outcome**, about 8.1%. Only starts in the bottom right cell contribute work credit.

| Five brakes at 5 fs | Failed at 1.25 fs | Passed at 1.25 fs |
| --- | ---: | ---: |
| Failed | 38,338 | 4,370 |
| Passed | 4,297 | 60,003 |

These counts give each oriented wheel one vote for each start. The designer comparison below counts every proposal, including repeats.

## Can self-play beat the local rule?

**No.** On the two fine grids self-play improved 114 of 120 starting wheels, but the local rule beat it on 76. Self-play delivered **0.348877** mean work credit against **0.356568** for the local rule. Their difference was −0.007691, with a paired 95% range from −0.012297 to −0.002884. The [registered test](../configs/eight-moves.json) failed. We kept the same choices at both resolutions. Refining the step reversed the winner on 36 of the 120 comparisons.

| Method | Mean work credit | Passing starts out of 15,360 | Improved wheels out of 120 | Distinct final drawings |
| --- | ---: | ---: | ---: | ---: |
| Starting wheels | 0.303274 | 8,102 | — | 120 |
| Self-play | 0.348877 | 8,794 | 114 | 120 |
| Local | 0.356568 | 8,938 | 116 | 117 |
| Supervised | 0.346920 | 8,776 | 112 | 120 |
| Fixed | 0.348822 | 8,793 | 115 | 120 |
| Frozen GPT-OSS | 0.310701 | 8,229 | 69 | 120 |
| Simultaneous | 0.340822 | 8,675 | 111 | 120 |
| Position | 0.343217 | 8,784 | 112 | 15 |
| Constant | 0.383059 | 9,360 | 120 | 1 |

**Most of the gap came from which starts worked.** Both the self-play and local designs passed 7,876 starts. Self-play alone passed 918, and the local rule alone passed 1,062. The net effect of those exclusive starts accounts for 0.007578 of the local rule's advantage. The difference on the shared starts contributes the other 0.000113.

Seeing the earlier edits helped the designer. It gained 119 starts and 0.008056 in mean credit over choosing on the original wheel each time. The paired range was +0.003671 to +0.012464. But changing opponents gave little advantage over a fixed opponent, just one start and +0.000056, with a range of −0.004154 to +0.004259. These are different questions. The constant answer yielded the highest mean by returning the repeating wheel every time.

### Which individual designs go to direct contact?

The [full results](../reports/eight-results.json) include all 7,680 decisions by reference to the published paths. The model saw 4,320 inputs, of which 3,825 were distinct. Each traversal of the scoring panel used 3,985,280 coarse and 1,070,080 fine launches. For the separate engineering search we inspect the 120 final proposals per player, including repeats.

| Method | Starting index | Chosen wheel | Passing starts out of 128 | Work credit |
| --- | ---: | --- | ---: | ---: |
| Self-play | 84 | `1010100000010101` | 80 | 0.398148 |
| Local | 117 | `0010000001000000` | 83 | 0.419587 |
| Reference | — | `0000000000000000` | 78 | 0.383059 |

These scores use interpolated fields. The direct contact test recomputes forces on the individual atoms throughout each trajectory.

[Replay the full paths](../site/README.md#replay-eight-moves) side by side, inspect the atoms and export the choices and scores for every drawing.

[Does the self-play finalist need all six changes?](restore-symmetry.md) We will compare it with every way of restoring one or more sites to cut zero.

## Do the six cuts work together?

We [tested every subset](restore-symmetry.md#which-changes-can-we-undo) of the self-play wheel. The five-edit alternative gained eight starts and gave up six. No strict subset matched the original work credit while retaining every previously successful start.

## What did each tooth buy?

[Restore one tooth at a time](../site/README.md#which-teeth-matter) on the selected wheel. [The study](restore-symmetry.md) checks all 64 combinations against the same 128 starting states.

## Which finalist worked under direct contact?

**The self-play drawing passed 80 starts, the local drawing 75 and Uniform 81.** The relative order of the two edited finalists reversed on this calculation. The self-play gear kept the same count it had on the fine fields, but five starting states changed from success to failure and five others changed back. The local gear lost eight successes and gained none.

| Gear | 5 fs | 1.25 fs | Both / 128 | Gained / lost vs Uniform | Matched work at 5 fs | At 1.25 fs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 82 | 89 | 81 | 0 / 0 | — | — |
| Self-play | 85 | 84 | 80 | 12 / 13 | +0.02119 pp | +0.01237 pp |
| Local rule | 79 | 84 | 75 | 4 / 10 | −0.00575 pp | +0.00862 pp |

The last columns are changes in the share of input converted to uniform work, in percentage points. The self-play comparison uses 68 shared starts and the local comparison uses 71. The self-play gear improved this fraction at both step sizes but lost five starts against Uniform at 1.25 fs. Neither wheel met the full criterion. These two individual results leave the scores across all 120 original drawings unchanged.

The [direct report](../reports/eight-finals.json) checks 2,560 launches and their reverse traversal, each covering 866,880,000 integration steps. We reconstructed the matched fractions and all pass counts separately from the [recorded observations](../reports/eight-finals.json.gz). A lost monitoring connection did not interrupt the two completed traversals on the Spark.
