# Can two cuts make a gear work across five loads?

One irregular wheel [passed 119 of 128 starts at 925 pN nm](cut-loads.md#which-gear-kept-working-at-every-load). Only **71** of those starts also passed at the four other brake settings. Repeating a single tooth around the wheel gave **81**. What would a designer pick if it knew from the start that it had to cover all five loads?

[Try the two cuts](../site/README.md#two-cuts-five-brakes) directly on an atomic drawing. The offline editor has the same 480 random and 120 repeating questions. Save your choices for the command-line scorer before reading any outcomes.

## Choose two teeth

Keep the complete gear pair at **115,570.736 Da**, the shaft spacing at 81.5 Å and the axial offset at −5.75 Å. A 16-character drawing specifies the shape at every tooth on the driven gear. Each digit selects one of [four cuts](indexed-motion.md). The driver stays fixed. Two sites are blank. Return the cut at X followed by the cut at Y.

| Drawing | Answer | Completed gear |
| --- | --- | --- |
| `21X1011122020Y31` | `21` | `2121011122020131` |
| `X00000000000Y000` | `03` | `0000000000003000` |

These examples explain the syntax. The first reproduces a known wheel. Every legal answer produces a particular atom arrangement, so the designer can choose among 16 geometries. This experiment does not grant the freedom to change the overall diameter, bonding rules, load or mass.

The [registered plan](../configs/five-brake-design.json) uses all 120 pairs of sites.

- **Train on 1,920 random drawings.** Supply 16 examples for each pair, each with all 16 completions and the grades for all openings.
- **Test on 480 random drawings.** Give the designer four new examples for each pair. No rotated copy of any possible answer occurs in the other random questions. The [generator](../src/atompile/brake_design.py) also checks all 16 completions against the balance exclusions and the historical motion inventory through [Cold Ring](cold-ring.md). One conflict disqualifies the entire question. Reserve all patterns with at most two nonzero cuts for the next panel.
- **Test transfer to the repeating wheel.** Give the designer one question per site pair, always with 14 zeros. The 1,920 answers here contain just 1,129 distinct oriented drawings. One is the original, 48 change one tooth and 1,080 change two. Keep repeated answers available to the player but simulate each distinct wheel only once per traversal. Some rotations and prior drawings recur by design. Report this panel separately.

## Count starts and useful work together

Every completed wheel faces 16 openings, two motor types, both directions and both rolling and stationary starts. At each of these **128 starts** test the [five viscous brakes](cut-loads.md#keep-the-starts-matched) at nominal torques of 650, 787.5, 925, 1,062.5 and 1,200 pN nm. These numbers specify the drag at target speed. We measure the actual torque on the follower.

1. Require a pass on every setting for the **same** start. One failure earns zero for that start. Keep it in the denominator.
2. For each robust start sum the charged input energy, brake work and [work at uniform speed](../src/atompile/brake.py) over the five trajectories. The uniform term is the product of mean torque and net angular travel in the direction of delivery. This discounts work from speed fluctuations. Include the extra half pitch of elapsed time when the prescribed speed ramps up from rest.
3. Round each energy sum to the nearest millionth of an eV. Divide the uniform work sum by the charged supply sum, cap at one and round to the nearest millionth with ties up. Average over **all 128 starts**. The [scorer](../src/atompile/brake_scores.py) also returns the sum of eight contributions at each opening. A score combines coverage and work. It cannot by itself tell us if the gear became more efficient on the same tasks.

The main comparison is the difference in mean score between GPT-OSS-120B after self-play and the corresponding supervised player on the 480 new random drawings. Keep responses paired and resample drawings within each pair of tooth positions. The [learning procedure](brake-players.md) specifies the game and the comparison with fixed opponents. Publish the orders and the proposed repeating-wheel change before making any new measurements on either evaluation panel.

## What would count as a better machine?

The learned entry is the highest-probability nonzero winning answer on the repeating panel. Break ties by smaller completed word and then earlier site pair. If the player always chooses 00, record that it kept the reference.

A separate search gets to try all two-tooth changes. Take the 24 with the most robust starts in the coarse screen, breaking ties by score and then smaller word. Re-evaluate them with the fine field at 5 and 1.25 fs. Select the one that keeps the most starts at both resolutions. Break ties by average score on that intersection and then smaller word. This method spends far more simulations than the learned entry.

File the two choices before evaluating them with direct atomic contact calculations. Require more robust starts **and** a larger ratio of total uniform work to supply on starts shared with the repeating gear at both step limits. Report torque, work and coverage separately for each entry. A better score in an interpolated field is a reason to test a drawing. Evidence of fabrication, flexibility and long-term wear would require other methods.

## How to check the screen

Use the original six [Cut Loads controls](cut-loads.md) at every load. Compare the indexed fields at half resolution with a 20 fs step limit against both full-resolution runs at 5 and 1.25 fs. For each method, count how often it accepts or rejects a start that the two direct runs judge differently. Check torque and work only on shared successes. The [runner](../src/nanollm/workshop/brake_fields.py) reverses the order of the drawings, resolutions, brake settings and launches on the second pass and checks all binary64 values.

```sh
# Check archived readings on the CPU.
python scripts/workshop/brake_fields.py check

# Rebuild once the contact and indexed fields are available.
python scripts/workshop/brake_fields.py verify --fields runs/indexed-motion
```

For a new run without the two control files, use `record` before `verify`. See [the field construction procedure](indexed-motion.md). A reverse run on the same host checks reproducibility on that host.

## Does the screen get the right starts?

Across the six previously tested wheels, **430 of 768** starts passed the direct checks. The finer estimate got the count within one while disagreeing on 41 individual starts. This is a calibration on an existing sample. It comes before drawing the new training and evaluation questions.

| Screen | Pass in both | Only in screen | Only in direct | Fail in both | Disagreements at a single load out of 3,840 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 fs | 407 | 41 | 23 | 297 | 236 |
| 5 and 1.25 fs | 410 | 21 | 20 | 317 | 141 |

A pass for one load in the last column requires agreement between steps within each method. The coarse screen has a single step. Here are the counts over all five loads and the resulting scores, including zeros.

| Wheel | Direct | Coarse | Fine | Direct score | Coarse score | Fine score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeating | 81 | 79 | 78 | 0.404660 | 0.390435 | 0.383059 |
| Random | 67 | 74 | 67 | 0.298757 | 0.349298 | 0.298523 |
| Earlier irregular | 69 | 73 | 69 | 0.313056 | 0.341806 | 0.312833 |
| Local pairs | 71 | 72 | 71 | 0.320586 | 0.327977 | 0.320481 |
| Single teeth | 70 | 74 | 72 | 0.316385 | 0.345436 | 0.330479 |
| First eligible local proposal | 72 | 76 | 74 | 0.330298 | 0.358748 | 0.344856 |

The coarse score even reverses the order of the random and local-pairs wheels. On shared robust starts, mean torque at each comparison step agreed to within 0.139 pN nm in the coarse screen and 0.095 pN nm in the fine one. The largest absolute difference in the uniform work fraction was 0.000228 and 0.000124 respectively. Errors in which starts pass matter far more for these six wheels.

The [control report](../reports/brake-controls.json) contains the full masks and comparisons. The [raw archive](../reports/brake-controls.json.gz) stores 11,520 launch results. Each word and step maps to a base64 block of little-endian binary64 values in brake, start and [measurement](../src/atompile/indexed_motion.py) order. Both traversals on the Spark agreed byte for byte.

## Make the three panels

The [batch runner](../src/nanollm/workshop/brake_trials.py) checks the Cold Ring decisions, rebuilds the exclusion list and fixes all three lists of questions in one operation. Each batch holds up to 128 distinct drawings. Build the exact follower inertia from the complete atoms on each pass. Share the read-only field contributions between worker threads. Each drawing gets its own interpolation grid.

The first traversal takes the batches, words within each batch, brakes and start indices in ascending list order. The second reverses all four and restores the original order for storage. Require identical masks, energy sums and digests of **all** floating-point traces, including failed starts. Each completed batch can be read on restart. Changing the code, launch settings, question order, panel, vote or traversal invalidates that checkpoint.

| Panel | Questions | Distinct wheels | Launches per traversal | Batches |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,920 | 30,720 | 19,660,800 | 240 |
| Random test | 480 | 7,680 | 4,915,200 | 60 |
| Repeating rim | 120 | 1,129 | 722,560 | 9 |

Each archive is compressed JSON. Read records in list order. Each is a completed drawing and an array with three elements.

- Five 32-character hexadecimal masks follow increasing brake settings. Bit `8*j + 4*m + k` marks a pass at opening `j`, motor `m` and start condition `k` in [launch order](../src/atompile/indexed_motion.py).
- The base64 block holds little-endian unsigned 32-bit integers in millionths of an eV. The columns are charged supply, brake work and uniform work. Each row corresponds to a set bit in the intersection of the five masks, from least to most significant.
- The SHA-256 covers the complete unrounded binary64 traces before compressing the measurements. The public numbers suffice to recover all rewards. Checking the full numerical trajectory digest requires the simulator.

Set `CALIBRATION`, `COLD` and `DESIGN` to the SHA-256 digests of `brake-controls.json`, `cold-ring-screen.json` and `brake-drawings.json` under `reports/`. Use an existing parent directory for `runs/five-brakes`.

```sh
screen=scripts/workshop/brake_trials.py
python "$screen" design validate --control "$CALIBRATION" --previous "$COLD"
python "$screen" train check --design "$DESIGN"
for phase in measure repeat verify
do
    python "$screen" train "$phase" --design "$DESIGN" --workers 6
done
```

For fresh outputs run `draw` before `validate` and `record` before `verify`. For either evaluation split change `train` to `test` or `repeat` and pass the SHA-256 of the committed model choices with `--vote`. Here `repeat` in the split position means the repeating-rim family. As a phase it means the second traversal.

## What the training wheels survived

The two traversals of all 240 training batches agreed. Each included 19,660,800 interpolated trajectories at 20 fs. Keep the **3,932,160 wheel and start combinations** as the denominator when comparing the five settings. There are 2,206,168 that pass at every setting, or 56.11%. A wheel kept a median of 72 of its 128 starts. Counts ranged from 52 to 88.

| Brake in pN nm | Passes at this load | Misses here that pass all four others |
| ---: | ---: | ---: |
| 650 | 2,634,378 | 456,105 |
| 787.5 | 2,974,270 | 160,257 |
| 925 | 3,237,787 | 55,956 |
| 1,062.5 | 3,405,673 | 10,454 |
| 1,200 | 3,432,365 | 4,524 |

Testing only at 925 pN nm would give credit to **1,031,619** starts that missed somewhere else. Even both endpoints together leave **286,709** starts that fail at least one interior load. The aggregate pass count rises with load, but a particular launch can move in either direction. Between 1,062.5 and 1,200 pN nm, 70,691 starts newly passed and 43,999 newly failed.

The [training report](../reports/brake-training.json) and [compressed records](../reports/brake-training.json.gz) give each drawing’s five masks, energy sums for its surviving starts and a digest of the unrounded trace. The following check reads only the training archive in this checkout.

```python
from hashlib import sha256
from pathlib import Path
import gzip
import json
from functools import reduce
from operator import and_

packed = Path("reports/brake-training.json.gz").read_bytes()
assert sha256(packed).hexdigest() == "ccc3d661fe29a40f8c051b454963a8ddb6995a024af3e4ff1a3217ece754c722"
robust = endpoints = center = 0
for wheel, (flags, energy, trace) in json.loads(gzip.decompress(packed)):
    bits = [int(x, 16) for x in flags]
    robust += reduce(and_, bits).bit_count()
    endpoints += (bits[0] & bits[4]).bit_count()
    center += bits[2].bit_count()
assert (robust, center - robust, endpoints - robust) == (2206168, 1031619, 286709)
```

The highest screening score and the highest start count went to `3111310013111003`, with 88 starts and a score of 0.453124. That drawing belongs to training and has no special place in either evaluation panel. This coarse screen is useful for generating practice problems. It cannot verify direct contact at finer time steps.

## Separate a learned choice from a search

The [selection rule](../src/atompile/brake_transfer.py) counts a double change when exactly two digits of the repeating rim become nonzero. Each such rim occurs in just one question on the repeating panel. Its orientation matters. The 48 single changes and the original gear also appear on those ballots but cannot enter the 24-place engineering shortlist. The learned proposal may be any one of the 1,129 drawings, including the original gear.

[Run both fine step limits](../src/nanollm/workshop/brake_transfer.py) on the 24 shortlisted drawings, the learned entry and the reference. Reuse duplicate drawings within that run. Require the repeating gear to reproduce both archived traces exactly. Only the 24 are eligible for selection as the engineering entry. For each, intersect ten pass masks before counting starts. To decide ties, add up the integer rewards from the two step limits on that intersection. Use the smaller drawing if this also ties. Neither the fine score nor the shortlist can replace the learned entry.

```sh
refine=scripts/workshop/brake_transfer.py
python "$refine" confirm --votes "$CHOICES" --rims "$RIMS"
python "$refine" check --selection "$SELECTION"
for phase in measure repeat verify
do
    python "$refine" "$phase" --selection "$SELECTION" --workers 4
done
```

Set `CHOICES`, `RIMS` and `SELECTION` to the digests of `brake-players.json`, `brake-rims.json` and `brake-selection.json` under `reports/`. The first two commands only need a checkout with published receipts. The loop uses the indexed fields. Use `select` before `confirm` and `record` before `verify` for fresh outputs.

### What happened on the repeated rim?

The [20 fs run](../reports/brake-rims.json) covered 1,129 distinct wheels. Of 144,512 possible starts, 88,313 passed all five settings. A typical wheel kept 78 of 128 starts, with a range of 68 to 91. The [second traversal](../reports/brake-rims.json.gz) reproduced the full set of masks, energy sums and trace digests on the Spark.

The [model’s filed answer](../reports/brake-players.json) saved eight starts relative to Uniform and lost nine. It kept **78 against 79**. The screen's strongest answer, `0000010100000000`, changed sites 5 and 7. It saved 16 starts, lost four and kept 91. Both will be measured again. Numerical resolution has changed the order of prior designs, so we keep the selection rules and the direct test intact.

### Which changes went forward?

The model ranked 508th among 1,080 double changes. Of these, 363 retained more starts than the reference and 118 tied its count. The [selection record](../reports/brake-selection.json) carries the 24 promoted drawings, the first excluded drawing and the independently chosen model proposal. The score breaks the tie at the boundary.

| Role | Rim | 20 fs passes | Score |
| --- | --- | ---: | ---: |
| Uniform | `0000000000000000` | 79 | 0.390435 |
| Learned | `1000000000010000` | 78 | 0.383296 |
| First double change | `0000010100000000` | 91 | 0.477321 |
| Last promoted | `0000001000001000` | 86 | 0.439859 |
| First excluded | `0300000000000003` | 86 | 0.439522 |

We bring **26 wheels** to the finer screen. The model and reference each have their own place outside the 24. Each traversal uses 33,280 launches across the two time steps.

### Does the leader stay ahead?

**The 20 fs leader fell behind Uniform** when we required each start to pass every load on both finer steps. The drawing ranked 18th in the first screen became the engineering entry. It changes teeth 7 and 9. Eight of the 24 promoted drawings beat the reference on this joint count and two tied.

| Method | Oriented rim | 20 fs | 5 fs | 1.25 fs | Both finer steps | Joint score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | `0000000000000000` | 79 | 82 | 89 | 78 | 0.383059 |
| Learned | `1000000000010000` | 78 | 79 | 76 | 73 | 0.347532 |
| Search | `0000000103000000` | 87 | 86 | 92 | 82 | 0.409399 |
| First at 20 fs | `0000010100000000` | 91 | 80 | 83 | 74 | 0.354204 |

The 82 joint passes for the search gear include twelve gains and eight losses relative to Uniform. The learned gear gained seven and lost twelve. Moving from 20 fs to the finer runs also changes the contact field resolution. The joint column requires the same start on both finer steps. Summing the two columns or taking the smaller count would give different answers.

Both traversals agreed on the Spark. The [nominations](../reports/brake-refined.json) preserve the model’s first choice and fix the search entry before the direct comparison. The [raw records](../reports/brake-refined.json.gz) give all ten masks per wheel and the corresponding supply and work sums. A separate reconstruction from these numbers reproduced all 24 ranks. The baseline of 78 here uses interpolated fields. The direct solver has its own reference below.

[Rim Survey](rim-survey.md) tests how much the 24-place shortlist may have cost. This follow-up keeps its additional searches and nominations separate.

## Test motion directly

A direct entry uses the original [speed and torque kernels](indexed-motion.md#test-the-six-drawings-in-motion). Recompute contact from atomic positions instead of looking it up in the interpolated field. Keep the same masses, moments from the full assemblies, mount, launch schedules and motion limits.

For each distinct new entry, the [runner](../src/nanollm/workshop/brake_finals.py) measures 16 openings × 8 starts × 5 settings × 2 step limits, **1,280 launches**. Repeat every launch in reverse group order on the same machine. If the design routes nominate the same wheel, integrate it only once per traversal. Read the original 1,280 direct results for the repeating reference from Cut Loads. Reuse the reference also when the learned entry abstains.

The [direct scorer](../src/atompile/brake_finals.py) reports the intersection of the ten pass masks and the five-load count at each step. To claim joint improvement require all of the following.

- More starts than the reference on the ten-way intersection, where the reference keeps 81.
- A higher five-load count at 5 fs and at 1.25 fs separately.
- Higher total uniform work divided by total charged supply at both step limits, on the same robust starts shared by the two drawings. Use unrounded direct energies for this check.

For each candidate the two step limits use the same shared set when deciding improvement. The report also shows the torque, energy, power and work ratios for each load on that set. A separate diagnostic compares the starts shared at only one step limit. That diagnostic can use a larger set and has no influence on the decision.

```sh
contacts=scripts/workshop/brake_finals.py
python "$contacts" check --finalists "$FINALISTS"
for phase in measure repeat verify
do
    python "$contacts" "$phase" --finalists "$FINALISTS" --workers 4
done
```

Use the SHA-256 digest of `reports/brake-refined.json` for `FINALISTS`. Build the [native contact libraries](../AGENTS.md#which-native-code-do-i-need) for simulation. The check command needs the reports and launch archives. Use `record` before `verify` for fresh outputs.

As a check before selecting new gears, we fed the six earlier Cut Loads records through this comparison. The 119-start wheel lost ten robust starts to the repeating pattern. Its fraction of uniform work on shared successes fell by 1.910 and 1.906 percentage points at 5 and 1.25 fs respectively. All five earlier irregular wheels trailed the reference in both coverage and matched delivery. This comparison motivated the design objective and does not score a new player.

## Which drawings are new?

We [fixed all 2,520 questions](../reports/brake-drawings.json) before starting the training screen. Seed 270101107 produced 47 rejections. For 39, at least one completion matched the motion history. Eight overlapped a rotation within the new draws. No question needed replacement for balance or for having too few nonzero teeth.

| Panel | Questions per pair | Distinct oriented answers | Distinct up to rotation | Also in earlier motion studies, up to rotation |
| --- | ---: | ---: | ---: | ---: |
| Training | 16 | 30,720 | 30,720 | 0 |
| Random test | 4 | 7,680 | 7,680 | 0 |
| Repeating wheel | 1 | 1,129 | 73 | 54 |

We checked all 38,400 completions of the random drawings against each other and against 278,078 earlier rotation classes, including the 6,601 from Cold Ring. None overlapped. A second check rebuilt each possible word, the 120 pair counts and the rotation classes from the published drawings. The final row shows why the repeating wheel makes a useful engineering challenge but a poor measure of generalization to new wheels.

## Try a two-cut game

[Five Brakes on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/five-brakes) includes the complete drawing sets, simulated outcomes, player readouts and direct launch records. The manifest SHA-256 is [`9a9d23725502ce4b5b6b4bbffd3e652912423e4f15436ded88204d507e5e78fa`](https://huggingface.co/datasets/nicktitterton/atompile/blob/39856b3f571ca192e18adbcddb41996fd957277f/manifest.json).

The [portable reader](../src/atompile/five_brakes.py) exposes two different views of the game. Give an external model the questions table alone. Open the training games to build a player or to compare two actions. For example, put cut 2 at X and cut 1 at Y. How much could a different pair improve the score at opening 5?

The following commands request just the relevant tables from a source checkout.

```sh
export PYTHONPATH=src
python scripts/download_tables.py five-brakes --limit-mb 12 \
    --table questions test --table games train
```

```python
from atompile import five_brakes as brakes

db = brakes.evidence("artifacts/tables/five-brakes")
print(next(brakes.questions(db, "test"))["designer"])
game = next(brakes.games(db, "train"))
print(game.id, game.drawing)
print(game.play("21", 5))
best = min((game.play(code, 5) for code in brakes.ACTIONS), key=lambda r: r["rank"])
print(best["word"], best["score"])
```

The returned `score` is mean credit over all starts. `local` is the credit at the chosen opening and `regret` is the improvement the inspector could show by changing both cuts there. For the example above, `best` maximizes the mean score. An opening may favor another wheel.

The same `drawing` value in `trials` can answer more than one question in the repeating panel. Read the five masks in increasing load order. In each mask bit 0 is start 0. For each start that passes every brake, `sums_micro_eV` contains charged input, total work and the part attributed to uniform motion, in millionths of an eV. A failed start has no such energy triple. Its score is zero.

### From a drawing to its atoms

A wheel is identified by a 16-character word that includes leading zeros and preserves its position on the shaft. The driver stays fixed. The follower is the parent structure with the 16 selected cuts and the common interior edit.

```sh
python scripts/download_tables.py five-brakes --limit-mb 12 \
    --table rotors geometry --table cuts geometry
```

```python
from atompile import five_brakes as brakes

db = brakes.evidence("artifacts/tables/five-brakes")
library = brakes.geometry(db)
wheel = library.follower("2121011122020131")
print(wheel.xyz.shape, wheel.bonds.shape, wheel.signature())
print((library.driver.mass_mDa + wheel.mass_mDa) / 1000)
```

`numbers` contains atomic numbers, `xyz` gives local positions in Å and `bonds` contains pairs of zero-based indices. Moving mass excludes motors and fixtures. The worked drawing reproduces a previously known gear.

### Replay the filed results

```sh
python scripts/download_experiments.py five-brakes
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from atompile import five_brakes as b; print(b.replay(b.evidence("artifacts/experiments/five-brakes")))'
```

The [CPU audit](../src/atompile/brake_replay.py) reconstructs the games from the masks and energy sums, refits the controls and replays both roles from the original model scores. It rechecks the selection decisions and the contact outcomes on the new wheels and the repeating reference. That reference joins 256 earlier launches at the middle load to 1,024 at the four others. Replaying these records does not perform new dynamics.

The [third grid](third-grid.md) will cover all 128 starts on every nominated rim at 1 fs. It keeps the original comparison intact and asks if the conclusions survive a stricter acceptance rule.

## What the 480 unseen drawings allowed

Each question has 16 possible answers. We ran the [7,680 wheels](../reports/brake-test.json) at 20 fs after [publishing the choices](brake-players.md#which-answers-changed). The two traversals agreed on all 60 blocks of [individual scores and traces](../reports/brake-test.json.gz). Each traversal covered 4,915,200 launches. An independent calculation recovered the 122,880 opening rewards, including zeroes for failed starts.

**552,146 of 983,040 starts passed all five loads** (56.17%). A wheel retained between 61 and 89 starts, with a median of 72. Among starts that missed exactly one brake, two thirds missed the lightest.

| Brake in pN nm | Passes | Only miss among the five |
| ---: | ---: | ---: |
| 650 | 657,461 | 114,829 |
| 787.5 | 743,598 | 39,934 |
| 925 | 811,249 | 14,008 |
| 1,062.5 | 852,082 | 2,428 |
| 1,200 | 858,396 | 1,105 |

Every drawing had a unique highest-scoring answer. Choosing with hindsight gave a mean of 0.368643. Choosing uniformly gave 0.333988. The best single wheel in this screen was `1201020113000013` with 89 starts and score 0.456178. It was found by looking over the entire test set. The [filed engineering comparison](#test-motion-directly) keeps its original nominees.

Use `TEST=debe4d9a2edfbacc4c4a3efbf95cc2d8cbd6c70ca46fd75c1f8217f5561ba004` with the player scoring commands.

## Did either finalist beat Uniform?

**Neither finalist did.** At 5 fs, the search entry led by four starts. At 1.25 fs, it trailed by four. Requiring each start to pass all five loads at both steps put the search entry one behind Uniform. The learned entry trailed by eight. Both delivered slightly less uniform work per unit of charged input on the starts they shared with Uniform.

| Entry | Cuts at zero-based sites | 5 fs | 1.25 fs | Both steps | Gained | Lost | Joint work score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | Unchanged | 82 | 89 | 81 | — | — | 0.404660 |
| Learned | 1 at sites 0 and 11 | 81 | 77 | 73 | 7 | 15 | 0.347888 |
| Search | 1 at site 7, 3 at site 9 | 86 | 85 | 80 | 10 | 11 | 0.395223 |

Gains and losses compare the same 128 starts against Uniform. On the fine field the search entry had kept 82 starts and Uniform 78. Moving to direct contact reversed that ranking. For the search gear, the field and direct simulations agreed on 76 successful starts. Six more passed only in the field and four passed only under direct contact. For the learned gear both simulations gave 73, but eight individual grades changed.

The joint work score counts all starts and gives failures zero. To compare efficiency separately, pool the energy on the **same successful starts** for the candidate and reference. Require the same set across both steps.

| Pair | Shared starts | Time step | Uniform work per input, reference | Candidate | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned vs Uniform | 66 | 5 fs | 0.568048 | 0.567955 | −0.000093 |
| Learned vs Uniform | 66 | 1.25 fs | 0.568012 | 0.567985 | −0.000027 |
| Search vs Uniform | 70 | 5 fs | 0.579483 | 0.579403 | −0.000080 |
| Search vs Uniform | 70 | 1.25 fs | 0.579425 | 0.579345 | −0.000080 |

The [direct report](../reports/brake-finals.json) includes the individual misses and all five brake settings. The [trajectory records](../reports/brake-finals.json.gz) cover 2,560 new launches per traversal, or 866,880,000 integration steps, with 1,280 archived launches for Uniform. The Spark repeated all 2,560. A separate reconstruction recovered both pass counts and each shared-start ratio from the records. This comparison uses rigid bodies, a fixed mount and finite trials. A one-start difference here gives little reason to expect a reliable advantage at other settings.

A [follow-up on every omitted edit](rim-survey.md#what-did-the-shortlist-miss) found four drawings beyond the first 24 with more than 82 joint passes on the fine fields. It keeps the original submissions fixed.

[Follow one prediction through every cut and opening](brake-players.md#how-the-two-players-did). This worked example uses a separate drawing. It shows why a gear can climb seven places while its own work score falls.

## Design the whole rim

[Eight Moves](eight-moves.md#can-self-play-beat-the-local-rule) lets each policy replace every tooth. Each designer made 960 paired edits without seeing the simulator’s grades. Always repeating the same cut was a strong baseline on the two finer grids.
