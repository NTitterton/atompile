# Can a designer use one failed draft to improve the next build?

[AtomPile tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/rebuild) · [GPT-OSS-120B adapters](https://huggingface.co/nicktitterton/nanollm/tree/rebuild-players) · [Exact downloads](../RELEASE.md#download-the-follow-up-experiments)

In [Shims](shims.md#did-self-play-improve-the-mounting) a simple correction for two measured errors worked at least as well as the trained designers on the main score. In [Rebuild](../configs/rebuild.json) every player starts with that same correction. If the machine fails, it gets one chance to try a different mounting, possibly with different teeth. Does learning against an opponent make that chance more useful?

**We set the design and scoring rules in advance.** We wrote the plan after seeing Shims, the initial [two-attempt control](mounting-repeats.md#is-a-second-try-still-useful-after-a-finer-check) and the first single-prompt replay. The 1.25 fs result for that control was still unknown when we chose the numerical check. The input to the language model is a description of an installation and a short menu. The six options use existing designs from [Two Drives](two-drives.md). The study tests selection among physical edits. It cannot establish that a model can invent an arbitrary new geometry.

## When is a second try worth training for?

For the simple rule, try Shims E first and then A on failure. On the **same 128 training sites** and over the same 16 pitches, record the gain over E twice. First score the choice at the step used to choose it. Then score the same choice at 1.25 fs. Do this separately for choices made at 20 and at 5 fs.

Before fitting, check that the mean gain stays positive and moves by less than the original gain in each comparison. If either check fails, investigate the numerical sensitivity before continuing. Show the intervals and the longer-run result separately. A positive result would establish a reason to try a second mounting in this experiment. It would still leave individual rankings and simulation fidelity in question.

**Both checks passed on the paired training data.** At 1.25 fs the E-then-A rule gained 0.03076 over E when chosen at 20 fs, and 0.03564 when chosen at 5 fs. Both gains fell by 0.00537 from the selection step. See [the intervals and 48-pitch results](mounting-repeats.md#did-the-benefit-survive-refinement). The smaller long-run panel gave different signs across resolutions for choices made at 20 fs. Keep endurance separate. We began the new training simulations and prompt processing after verifying these checks.

## What can change?

Each move describes a whole assembly. The follower has mask 963 throughout. All distances below are in Å. The register counts follower teeth. A corrected mounting subtracts the observed spacing and axial errors, rounded to increments of 0.05 and 0.2 Å respectively. The simulator still adds the full errors when installing the pair.

| Move | S8 mask | Spacing before correction | Axial offset | Register | Corrected |
| --- | ---: | ---: | ---: | ---: | --- |
| Draft | 0 | 81.5 | −5.75 | 5 | Yes |
| A | 0 | 82.1 | −2 | 0 | No |
| B | 0 | 82.1 | −2 | 0 | Yes |
| C | 0 | 81.122067 | −5.63795 | 0 | Yes |
| D | 128 | 81.122067 | −5.63795 | 0 | Yes |
| E | 0 | 82.208954 | −0.353894 | 0 | Yes |
| F | 832 | 82.208954 | −0.353894 | 0 | Yes |

C and D share their axes. E and F do too. Within each pair the only edit removes carbon atoms from each driver tooth and caps exposed bonds. Measure those effects separately from the value of choosing to retry. **Rebuild letters name new actions.** The draft, A and B correspond to Shims E, A and D respectively.

1. Run the draft for eight starts at 20 fs. Use both prescribed speed and steady torque. In each drive start forward and backward, in motion and at rest. The score is half the fraction passed plus half a point if all eight pass.
2. Stop if all eight pass. Otherwise give the designer and tester the installation, the eight verdicts and the possible edits. They simultaneously pick one letter and one start respectively. Test all eight starts of the proposed assembly, including the one the tester picked.
3. Install the proposal only if it **strictly improves** the draft score. Keep the draft in a tie. At most 16 starts per installation inform this choice. The retained machine faces the entire independent test. There is no opportunity to switch back.

The physical measurements cover every action so each policy can be judged on exactly the same data. Simulations of unused proposals cost real compute. We count these separately from the launches required by a single policy.

## How are choices locked?

The [runner](../src/nanollm/workshop/rebuild.py) draws 384 new installations. It checks for overlap with Shims, Two Drives and the earlier sites excluded there. The first 32 and first 48 of the same 384 supply the smaller-step and longer tests. The training group excludes the 128 Mounting Repeats sites.

| Stage | Sites | Pitches | Maximum step, fs | New starts | Required before it starts |
| --- | ---: | ---: | ---: | ---: | --- |
| Train, C to F | 1,408 | 16 | 20 | 45,056 | Original Shims training tables for the other three machines |
| Opening draft | 384 | 16 | 20 | 3,072 | Publish training results and adapter digests |
| Screen, A to F | 384 | 16 | 20 | 18,368 | Publish the proposed repairs and tester choices |
| Test, all | 384 | 16 | 5 | 21,440 | Publish the retained machines |
| Refine, all | 32 | 16 | 1.25 | 1,760 | Use the same retained machines |
| Endurance, all | 48 | 48 | 5 | 2,656 | Use the same retained machines |

This plan calls for **92,352 new launches**. When A and B are the same physical mounting, run it once per site and panel. Record both letters and keep the shared result. Use `python scripts/workshop/rebuild.py plan` to check the counts and input hashes before running anything.

## How will we tell whether learning helped?

Start each of three seeds from GPT-OSS-120B. Use the [same optimizer, frozen layers and four supervised plus six reward passes as Shims](../configs/shims.json). For each proposed action the training game uses the outcomes of the assembly that would actually be installed. The designer gets half a point for passing everything and half a point for passing the tester’s chosen start. The tester gets the negative. With a uniform tester the expected reward equals the deployment score. Compare supervision, reward learning with a uniform tester and self-play. Use a batch of one throughout the model for each new request.

**The primary comparison** is the mean score of self-play minus supervision at 5 fs over 384 new installations. Average the three paired seed differences within each installation before resampling. Draw 8,192 bootstrap samples of whole installations with replacement. Report the 5th and 95th percentiles. This measures uncertainty from installation sampling conditional on the fitted players.

Also check all-eight successes, unchanged designs, reversals on second measurement, starts passed under each drive and work on shared successes. Compare against the draft alone, always trying A, the best fixed retry on training sites, two rules using the 32 closest training sites, uniform random retry, the base model and the best result in hindsight. One neighbor rule adds a unit of distance for each differing draft verdict. Keep the operating conditions and call budget equal for all retry methods.

### Does the designer use the reported failures?

- On a second inference pass, swap the two directions within each drive and speed pair in the reported draft. This preserves all four pair counts. Keep the real measurements for the decision to install. Report changes in proposals, tester actions, final machines and score. The diagnostic tests sensitivity to incorrect feedback. It cannot tell us how a separate policy trained without feedback would perform.
- Compare with reassigning the same mix of proposals among installations that need a retry. Compute the exact expected score with the destination site's own mounting and real draft. This checks how much the match between proposal and installation matters.
- For the learned tester, compare its probability of finding a failed start to equal weights and always choosing reverse from rest under steady torque. Count failures on the assembly actually installed.

All measurements use the same rigid-rotor simulator. Refining the step and tripling the time are separate checks. Neither validates the force law or demonstrates that the machine could be manufactured.

### Compare with the strongest simple rule

A rule can look unusually good on the sample used to pick it. We will compare self-play with **all four** deterministic controls that have the same trial budget. This [supplementary comparison](../scripts/workshop/rebuild_controls.py) was specified before the Rebuild launches or fit. It leaves the primary test against supervision unchanged.

- Use the same 384 installations at 5 fs and the installed machines. The four controls are always A, the best fixed letter from training, nearest training sites by conditions and nearest sites using both conditions and draft feedback.
- Compute self-play minus each control for mean score and the probability of passing all eight. Pair at the installation, averaging the three trained seeds before drawing the same 8,192 bootstrap samples as the main comparison.
- For these eight contrasts together, use Bonferroni percentile limits of 0.625% and 99.375%. That targets 90% simultaneous coverage, subject to bootstrap approximation. These intervals describe sampled installations for the fitted policies. They do not cover changes in model fitting or physical assumptions.
- For each metric, the difference against the best rule is the smallest of the four differences. Take the smallest lower bound and the smallest upper bound separately. The rule with the best score can differ from the one that passes every start most often. A tie stays visible.

For individual examples, use the first trained seed and the control with the highest **test score**, with ties broken in the order above. Count reverse starts from rest at steady torque where only self-play passes and those where only the rule passes. Show the first installation in each nonempty group. If there are no disagreements there, use the first installation with physically different deployed machines, if one exists. These outcome-selected examples illustrate what happened. Use the full panel for performance claims.

The first command restores the comparison and writes the example requests. The second simulates each of those requests. The last checks both recorded work and pass decisions, the extrema, the step counts and the local trace digests. This exact replay check targets the original Spark build. Other hosts may give different numerical results.

```sh
python scripts/workshop/rebuild_controls.py --download --requests runs/inputs --verify reports/rebuild-controls.json
for request in runs/inputs/*.json
do
  test -f "$request" || continue
  name=$(basename "$request" .json)
  nanollm drives "runs/pairs/$name" --request "$request"
done
python scripts/workshop/rebuild_controls.py --download --replays runs/pairs --verify reports/rebuild-controls.json
```

## Try an observation without measuring alternatives

The [game code](../src/atompile/rebuild_game.py) can build an input from the exact installation and eight draft bits. Positions use the error coordinates in [Rivals](../configs/rivals.json), each in the range −1 to 1. Use a zero-based starting tooth. Here the reported draft is an illustration.

```python
from atompile import rebuild_game as game

site = dict(start=2, span=0.5, axial=-0.25, load=0.0, pitch=0.1, diameter=0.0)
bits = [1, 1, 1, 1, 1, 1, 0, 1]
print(game.prompt(site, bits))
print(game.swap(bits))
print(game.request(site, "D"))
```

The prompt shows the cuts, coordinates and register of every permitted machine. It discloses only the draft results. The last line produces an input for [`nanollm drives`](two-drives.md#change-the-teeth-or-mounting). The example chooses D manually.

### Three different indices

- A designer proposal from 0 through 5 means A through F. A tester action from 0 through 7 means a start. These are also the actions in the [PettingZoo environment](../src/nanollm/workshop/rebuild_env.py).
- An installed index of 0 means keep the draft. Indices 1 through 6 mean install A through F. For example, when A ties the draft the designer action is 0 and the installed index is also 0.
- The `candidate` field numbers physically distinct machines from zero in order of first occurrence. When A and B coincide, both have physical index 1. Then C has physical index 2 and installed index 3.

A game row stores seven sets of eight measurements. For a screening or training row, `game.matrix(row)` gives the 6 by 8 table of **rewards after selection**. It rejects all three evaluation panels. The draft can have a different verdict at 5 fs. Its original feedback remains in the prompt even then.

## Try the repair on another installation

Use a Python install of this checkout and a C11 compiler. The following local experiment measures a fixed proposal, D. It needs no training files, model, GPU or network. The example intentionally gives each machine one set of eight measurements.

```sh
nanollm rebuild runs/try-d --demo --letter D
nanollm drives runs/try-d-finer --request runs/try-d/request.json
```

The first command measures the corrected draft at 20 fs. If it passes all eight starts, the experiment stops there. Otherwise the simulator measures D at 20 fs and keeps it only if it improves the score. In the output directory, `draft.json` holds the initial machine, `alternative.json` holds a retry if attempted, and `request.json` holds the installed machine. The full inputs, verdicts, scores, failures and measurements at 20 fs are in `session.json`. The second command runs only the installed machine, now at 5 fs, and writes the atoms, bonds and traces alongside a local replay in `drives.html`. Those eight additional starts are for grading.

Use `--input installation.json` in place of `--demo` to specify your own [conditions](shims.md#choose-a-mounting-for-a-new-installation). An exported drives request is also valid. The command uses its operating conditions and constructs the same starting assembly for every policy. An existing machine in the input cannot change the starting design. Both commands use one simulator worker by default.

The following commands download different parts of Rebuild. The installed machine in the last command was selected at 20 fs. Its later verdicts can change. The recorded choice stays fixed.

```sh
nanollm rebuild runs/try-rule --demo --policy feedback --download
atompile rebuild --download
atompile rebuild --site 0 --policy league --seed 2731503 --request installed.json
```

The first command uses only `games/train`. The other two read `games/test` and `decisions/test`, with no simulator or trained model. Use `--json` to get every recorded comparison or the draft, offer, deployment and results of one site. Add `--swapped` to a model query to see what happens after exchanging forward and reverse observations. This corrupts only the input to the model. The rule deciding whether to install the proposal still uses the real measurements.

### How to run the trained player

The GPU path requires the [training environment](training.md#run-one-design-on-the-spark), a full pinned base checkpoint and unpacked adapter files. Use it in the project checkout containing those reports. A CUDA run reads one prompt at a time and scores only the legal vocabulary in the last block.

```sh
nanollm rebuild runs/try-policy --demo --policy league --seed 2731503 \
  --weights artifacts/experiments/rebuild-players --checkpoints .local/checkpoints
```

Use `--model-sha256` with the model manifest hash for a local build outside the release index. A self-play proposal includes the tester digit, its eight raw values, the corresponding frozen-model values and the differences used in the decision. A fully successful draft needs no model call in a live session. The benchmark records every proposal for comparison, including the ones it would skip.

The [export](../scripts/workshop/export_rebuild.py) contains all four roles for each of three seeds. The root adapter is the first self-play designer, chosen by seed order. Other policies have separate directories. The [independent replay](../scripts/workshop/replay_rebuild.py) checks both the actual and direction-swapped inputs and runs the first eligible example through the single-observation API. A mismatch in logits fails the replay even when the selected letter is the same.

```sh
python scripts/workshop/export_rebuild.py build --seal "$FINAL" --manifest "$DATA"
MODEL=$(python -c 'import json; print(json.load(open("reports/rebuild-players-export.json"))["model"]["sha256"])')
python scripts/workshop/export_rebuild.py audit --model-sha256 "$MODEL"
python scripts/workshop/export_rebuild.py audit --model-sha256 "$MODEL" --verify
python scripts/workshop/replay_rebuild.py --model-sha256 "$MODEL"
```

Here `FINAL` identifies the [precommitted machines](#run-the-three-stages) and `DATA` the [built dataset](#how-to-verify-the-archive). The model audit reads the training and test games and the test decisions. It recovers each loss trace and every recorded action without loading the base weights. The last command uses the GPU to recompute all scores from the original checkpoint. Small differences in the hardware or software stack can change the answer.

Two independent GPU runs on the Spark [reproduced all 70,656 logits](../reports/rebuild-players-replay.json) from the exported bundle. That covers 4,992 decisions on 384 original observations and the same number after swapping the two directions of the feedback. The first eligible example also matched the separate one-request path. The [CPU audit](../reports/rebuild-players-audit.json) checked the training histories, 11,520 recorded test decisions and the paired changes in score. Both runs used the same base revision, prompt width and machine.

## Prepare the players

The [batch check](shims.md#where-do-the-batches-first-differ) motivated an implementation choice before this fit. Process one request at a time through the frozen first 35 blocks, including on the training set. Right-pad every prompt to 384 with token 199999. Keep the optimizer batch at 16 in the trainable block. Score each fresh request in isolation through **all** blocks. The [player code](../src/nanollm/workshop/rebuild_fit.py) records the exact prompt bytes through hashes of the text and token arrays. After scoring, two requests that report identical feedback before and after the direction swap must have identical logits.

The 1,408 training drafts already exist in [Shims](shims.md#use-the-training-games). They take 534,152 tokens and the longest takes 380. Of these drafts, 1,301 would receive another attempt. The training input to block 36 occupies 3,114,270,720 bytes in bfloat16. A temporary cache allows the GPU to compute it while the CPU measures the four new alternatives. The cache contains no target labels. The fit verifies its hash, code, vocabulary, Torch and CUDA versions and matches its inputs to all seven measurements per site. Omit `--cache` on `fit` to build the inputs in memory instead.

### Run the three stages

Use the [checkout and native build](../AGENTS.md#checks) and the [Spark model environment](training.md#run-one-design-on-the-spark) with the pinned GPT-OSS-120B checkpoint. Use the project root as the working directory. These are the commands for a new run, starting before the training measurements. A checkout containing existing measured reports will verify their contents instead of overwriting them. A new machine or a new fit can produce different files. Use a separate working copy and retain all original commitments.

```sh
atompile download shims --table games train --limit-mb 10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/rebuild.py train --workers 4
python scripts/workshop/rebuild.py train --verify

cache=runs/rebuild-prefix
python scripts/workshop/rebuild_players.py prefix --cache "$cache"
python scripts/workshop/rebuild_players.py prefix --cache "$cache" --verify
python scripts/workshop/rebuild_players.py fit --cache "$cache"
python scripts/workshop/rebuild_players.py fit --verify
```

Use `--reserve-gb` for the filesystem receiving each output and `--checkpoints` for a nondefault checkpoint root. With an active inference service on the Spark, use `--guard-service` for GPU work. The two `--verify` calls after the cache and fit read files and run on CPU. The training check reconstructs the example order, supervision targets, simultaneous losses, regularization, reward and per-epoch counts from the logged scores. It does not rerun backpropagation.

1. Publish the training and fit reports. Set `FIT` to the SHA-256 of `reports/rebuild-fit.json`.
2. Measure the draft and compute all proposals. Publish the opening report and `reports/rebuild-choices.json`. Set `PROPOSALS` to the SHA-256 of that choices file.
3. Measure the screen and retain each policy’s better machine. Publish the screen report and `reports/rebuild-final.json`. Set `FINAL` to the SHA-256 of that final file. Only then measure the evaluation panels.

```sh
python scripts/workshop/rebuild.py opening --seal "$FIT" --workers 4
python scripts/workshop/rebuild_players.py propose
python scripts/workshop/rebuild_players.py propose --verify

python scripts/workshop/rebuild.py screen --seal "$PROPOSALS" --workers 4
python scripts/workshop/rebuild_players.py retain
python scripts/workshop/rebuild_players.py retain --verify

for panel in test refine endurance
do
  python scripts/workshop/rebuild.py "$panel" --seal "$FINAL" --workers 4
  python scripts/workshop/rebuild.py "$panel" --seal "$FINAL" --verify
done
```

The proposal and retention checks recover each action from the saved raw scores. The tester uses the difference between its own eight digit scores and those of the frozen model in float32. `retain` needs no GPU. The code checks file contents by digest. Publication times are separate evidence of the order in which the three choices became public.

## Read the comparison

The [score reader](../src/atompile/rebuild_results.py) treats each installation as one unit. A fixed rule has one prediction per installation. A trained method has three predictions, one from each seed. Within a paired comparison to a fixed rule, each of the three predictions faces the same rule. We average those differences at the installation before calculating the interval.

| Quantity | What it means |
| --- | --- |
| `proposed` | Counts by A through F, only on installations where the original draft failed |
| `installed` | Counts for the draft and A through F, including installations that needed no retry |
| `gained` and `lost` | All-eight passes gained or lost after replacing the draft, using that panel’s measurements of both machines |
| `uniform` | Exact expectation under one uniformly chosen retry. Both letters count if A and B coincide. |
| `raw_machines` | Seven machines run as built, without the retention rule |
| `offer_by_letter` | Six ways to offer the same letter whenever the draft fails, then apply the rule |
| `best_allowed_score` | Hindsight best among the six results that the screen could retain. Even with hindsight the screen may prevent a useful replacement. |
| `best_score` | Hindsight best among all seven machines using the independent grade |
| `matched` | A pairwise comparison on the same sites at each setting, and a paired interval on the change in that difference |

For the last two rows involving hindsight, each site gets to pick a new best machine using the grading outcomes. These are limits on potential score, unavailable to the players. The uniform and reassignment calculations hold the **offer** rule fixed. A proposal that loses the coarse screen still leads to the draft in both calculations.

For energy, [match the same starting conditions](../scripts/workshop/rebuild_work.py) by drive, installation and seed. Compare only the starts that both policies pass. Report their number and the total passes of each policy across all starts. The energy fraction divides total brake work by total supply on those shared starts. Supply includes positive input work plus any decrease in stored mechanical energy. Separately report the paired change in brake work and supply per shared start, in eV. Count empty bootstrap samples and leave their ratios undefined. For D versus C and F versus E use a single copy of each physical pair, regardless of how many policies chose it.

### Reconstruct a report

After all three evaluation panels finish, the first command verifies the physical receipts, recovers every player action from the two sets of logits, refits the four controls from the training games and compares the frozen decisions. The second runs the same checks in read-only mode.

```sh
python scripts/workshop/rebuild_report.py --seal "$FINAL"
python scripts/workshop/rebuild_report.py --seal "$FINAL" --verify
```

## Restore a measured start as atoms

The [data archive](../reports/rebuild-dataset.json) holds 78,680 training and 47,296 test starts. Of these, 33,624 starts already appeared in Shims. The [reconstruction](../reports/rebuild-audit.json) checked all 125,976 measurements, five rotor graphs and the choice to retain or replace each installation. The 848 test games include different measurements of the same 384 installations.

The [archive builder](../scripts/workshop/pack_rebuild.py) stores the two intact rotors and three cut versions. There is one record per local graph in `rotors/geometry`. A different installation, rotation or seating phase uses the same local graph. The [reader](../src/atompile/rebuild_geometry.py) identifies the recurring rows on both intact graphs, applies each cut, adds the missing hydrogens and compares the result to every stored bond, coordinate and original atom index.

| Rotor | Mask | Atoms removed | Hydrogen caps added | Atoms left |
| --- | ---: | ---: | ---: | ---: |
| S8 | 0 | 0 | 0 | 4,518 |
| S8 | 128 | 96 | 40 | 4,462 |
| S8 | 832 | 264 | 104 | 4,358 |
| H16 | 0 | 0 | 0 | 11,882 |
| H16 | 963 | 928 | 320 | 11,274 |

The draft has 15,792 atoms. With the same follower, D has 15,736 and F has 15,632. A cap sits 1.095 Å along the broken bond from the surviving carbon toward its deleted neighbor. Both endpoints refer to the **intact rotor's local site numbers**. The combined bond list indexes positions in the finished driver followed by the finished follower.

For a completed archive use `rotors/geometry`, `games/train` and `measurements/train` to reconstruct a training launch. The following example uses the archive and digest from a local build. It needs no Torch, external CAD files, compiler or checkpoint.

```python
import json
from pathlib import Path

from atompile import rebuild_geometry as geometry
from atompile.snapshot import Snapshot

pin = json.loads(Path("reports/rebuild-dataset.json").read_bytes())["sha256"]
db = Snapshot("artifacts/experiments/rebuild", sha256=pin)
drawings = geometry.Drawings.from_tables(db)
site, trial = geometry.read(db, "train", 0, "D", "torque", "cold_reverse")
if trial["status"] != "unseated":
    state = drawings.launch(site, trial)
    print(state["positions_angstrom"].shape, state["bond_index"].shape)
    # With the optional ase dependency
    atoms, bonds = drawings.ase(site, trial)
```

Each atom has a `component`, `site` on that finished component and `source_site` on the intact graph. New caps have `source_site = -1`. Every other atom has `cap_from = cap_toward = -1`. Velocities are in Å/ps before conversion to ASE units. Cold starts have zero angular velocity on both shafts. A moving driver starts at one pitch per specified pitch time, with sign set by the load. The follower starts at half its speed in the opposite direction. Each spins about its own axis.

The seating phase comes from the measurement. An unseated machine has no measured starting pose. The reader refuses to invent one. The two drives can share the same launch geometry and still have different dynamics and different outcomes. These are rigid rotor initial conditions. The trajectories do not simulate covalent bond motion.

### How to verify the archive

A full build also needs the original Shims `measurements/train` table and the raw Rebuild receipts. After scoring, use a new output directory. The two audits each restore the compressed records into a separate temporary directory. They check the stored decisions against the fit and score reports, reconstruct the caps and verify the moments of inertia in the torque measurements.

```sh
atompile download shims --table games train --table measurements train --limit-mb 40
python scripts/workshop/pack_rebuild.py build
DATA=$(python -c 'import json; print(json.load(open("reports/rebuild-dataset.json"))["sha256"])')
python scripts/workshop/pack_rebuild.py audit --sha256 "$DATA"
python scripts/workshop/pack_rebuild.py audit --sha256 "$DATA" --verify
```

Join on `id` and `candidate`, then specify a `drive` and `case` to recover one start. A and B collapse into one physical candidate if both corrections vanish. Later candidates then shift down by one position. Always look up the index in the game row. Training measurements reused from Shims keep their original `source_id` and `source_candidate`. Their raw measurements are in that release. The new receipt table contains only measurements made for Rebuild.

### Inspect a decision offline

The [viewer builder](../scripts/workshop/rebuild_view.py) uses only the four evaluation tables and the two reports on frozen choices and grades. With a completed local archive, pass its manifest digest to the builder. The second command compares every byte with a fresh build.

```sh
python scripts/workshop/rebuild_view.py --archive artifacts/experiments/rebuild --sha256 "$DATA"
python scripts/workshop/rebuild_view.py --archive artifacts/experiments/rebuild --sha256 "$DATA" --verify
```

Save the [offline replay](../examples/assembly/rebuild.html) and open it locally. Choose a site, a rule and a grade. The first screen fixes which machine to install. Changing the grade leaves that choice in place. Trying a letter shows what the same screen would do with that offer. A draft that passes all eight never uses a retry. The last table always shows the original aggregate results, including when you swap the directions in a single model input.

Under **Measurement**, select the kept or rejected build, then a start. A failed launch shows the recorded reasons. A passing one shows the work at the brake and the supply. The drawing uses the measured seating phase. Coordinates round to the nearest 0.0025 Å and phase to 0.0000125 tooth for display. An unseated run has no drawing. The downloadable request keeps the original settings for `nanollm drives`. Its default rerun uses 5 fs over 16 pitches even if you select another grade in the viewer.

## What did the designers learn on the training games?

**The largest change was in the proposals.** On the training questions the base GPT-OSS model chose A 1,393 times out of 1,408. Every trained designer favored the two options near a shaft spacing of 81.12 Å. Every trained tester gave its highest probability to reverse from rest under steady torque on every training question.

The [training run](../reports/rebuild-train.json) added 45,056 physical launches for C through F and 1,516,129,960 steps. The draft, A and B reused Shims measurements. The draft passed all eight starts on 107 installations, leaving 1,301 eligible for a retry. On 646 installations some retry improved on the draft. On **644** the choice among A through F changed the score after the retention rule. Those are the informative examples for supervision.

| Policy or rule | Mean training score | Installations passing all eight |
| --- | ---: | ---: |
| Draft alone | 0.40736 | 107 |
| Base GPT-OSS | 0.45543 | 204 |
| Best fixed retry, D | 0.45783 | 200 |
| Supervised | 0.45891 | 200 / 203 / 203 |
| Uniform tester | 0.45956 | 206 / 203 / 203 |
| Self-play | 0.46012 | 200 / 211 / 205 |
| Best retry with hindsight | 0.53809 | 365 |

The three trained rows use mean scores across seeds 2731503, 2731504 and 2731505. Counts in each row use that order. All of these scores include the draft when it was kept. The training scores differ little across the learning methods. They say nothing yet about the primary comparison on new installations.

### Training cost and checks

- The Spark processed 1,408 distinct prompts containing 534,152 tokens, with a maximum of 380. Computing the frozen inputs took 3,201 seconds.
- Each seed used 164 supervised updates. Two branches then used 528 updates each, one with a uniform tester and one with a learned tester. The latter updates both players each time. The twelve adapters had 331,776 trainable parameters apiece.
- Fitting and scoring with the cached inputs took 298 seconds with 9.77 GB peak PyTorch GPU allocations. This excludes input preparation, simulation and verification. The [fit report](../reports/rebuild-fit.json) gives every adapter digest, objective and training trace check. The CPU audit repeated successfully on the Spark.

These reports fix the policies before testing the first draft on any of the 384 new installations.

## What did the designers propose?

We measured the [opening draft](../reports/rebuild-opening.json) at 384 new installations, then fixed every [designer and tester choice](../reports/rebuild-choices.json) before measuring A to F. This table includes the proposals at sites where the draft would already pass. All players saw the same six letters.

| Policy | A | B | C | D | E | F | Changed when directions were swapped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 377 | 0 | 7 | 0 | 0 | 0 | 6 |
| Supervised | 1 | 0 | 557 | 584 | 0 | 10 | 319 |
| Uniform tester | 24 | 0 | 439 | 664 | 0 | 25 | 293 |
| Self-play | 32 | 0 | 583 | 534 | 0 | 3 | 265 |

The base has a single answer per site. Trained policies show the sum over all three seeds. Of 384 reports, 97 were unchanged by swapping directions. Every model returned identical logits on those identical inputs. On the other 287, swapping directions changed 265 of 861 self-play proposals. This shows sensitivity to feedback. Whether that sensitivity helps requires the later measurements.

The self-play proposals concentrated on C and D, which differ only in the driver teeth. All three testers picked the stationary reverse start under steady torque at all 384 installations under both input conditions. Across two passes the Spark processed 291,360 prompt tokens. Each pass took about 16½ minutes for computing frozen states and player scores.

## Which machines stayed installed?

At 20 fs the draft passed all eight starts at 31 sites. That left 353 opportunities to try an edit. On 186 of these sites at least one of the six alternatives improved the coarse score. Each individual retry policy used the same allowance of 5,896 launches, including the drafts. Measuring the full set of options took 21,440 distinct launches, of which [18,368 were alternatives](../reports/rebuild-screen.json).

Here are the numbers of replacements among all 384 [final installations](../reports/rebuild-final.json). Trained policies list all three seeds in the same order as above. The last column counts sites where changing the feedback changed which machine was kept, with the same real scores for deciding whether to keep the draft.

| Policy | Replaced the draft | Different after swapping directions |
| --- | ---: | ---: |
| Always A | 64 | — |
| Always D | 100 | — |
| Nearest installations | 100 | — |
| Nearest including feedback | 96 | — |
| Base | 65 | 1 |
| Supervised | 92 / 92 / 92 | 32 / 35 / 35 |
| Uniform tester | 96 / 92 / 85 | 26 / 40 / 45 |
| Self-play | 88 / 86 / 88 | 30 / 33 / 35 |

Across the three self-play seeds, the direction swap changed 265 proposals but only 98 installed choices. None of the counts tells us how much a repair helped, or whether the replacement survives a smaller integration step. The [final choices](../reports/rebuild-final.json) are fixed for all three evaluation panels.

```sh
FINAL=df6c1d55a0208df5894b6f679c7487a5eda6e0aeded64a9bebfb0328ee0a231f
for panel in test refine endurance
do
    python scripts/workshop/rebuild.py "$panel" --seal "$FINAL" --workers 4
    python scripts/workshop/rebuild.py "$panel" --seal "$FINAL" --verify
done
```

## Did a single retry improve the installed gear?

**Yes for a second attempt. The [results](../reports/rebuild.json) leave the benefit of self-play over supervision unresolved.** At 5 fs on the 384 new installations, self-play gained 0.03120 over leaving the draft in place, with a paired 90% interval of +0.02110 to +0.04178. Its gain over supervised learning was 0.00304, with an interval of −0.00152 to +0.00803. Even picking one of the six replacements at random and applying the same screen gave a similar score.

A rule using only the 32 nearest training installations led the four planned deterministic rules. It improved on the draft at 64 installations and made 11 worse. It gained 30 complete passes and lost none. The table counts each installation once per seed. The uniform choice reports expected counts.

| Method | Mean score | All eight starts passed, out of 384 |
| --- | ---: | ---: |
| Stay with the draft | 0.40674 | 31 |
| Original GPT-OSS | 0.44271 | 52 |
| Supervision | 0.43490 | 45, 46, 46 |
| Uniform opponent | 0.43701 | 47, 47, 49 |
| Self-play | 0.43793 | 47, 50, 48 |
| Uniform random retry | 0.43894 | 50 on average |
| Always A | 0.44124 | 51 |
| Always D, chosen on training sites | 0.43766 | 48 |
| Nearest by installation | 0.45703 | 61 |
| Nearest including feedback | 0.45036 | 56 |
| Best allowed by the screen, in hindsight | 0.52132 | 95 |
| Best of all seven, in hindsight | 0.54622 | 105 |

Trying B wherever possible would have scored 0.45882 with 64 complete passes. We know this only after seeing all six results. It was absent from the four prespecified controls. The expected score of a random retry and the hindsight limits also require the results for every option.

### Did the model use the measurements?

Swapping the reported directions changed 265 self-play proposals and 98 installations over the three seeds. The true feedback gained just 0.00033 over those swapped reports, with a paired 90% interval from −0.00515 to +0.00602. Randomly reassigning self-play proposals among retry sites gave an expected 0.43901. Sensitivity to the order of the bits did not translate into a clear benefit from their correct assignment.

Each tester always chose reverse from rest on steady torque. This found a failed start 67.01% of the time on its partner’s final installs. Uniform choices found 25.00%. A fixed choice of that difficult start therefore reproduced the greedy tester exactly.

### What happened at the other settings?

The same proposals and retention decisions apply throughout. The smaller panels measure different samples, so compare each to its own 5 fs result. The difference below is self-play minus supervision.

| Installations | Standard 16 pitches, 5 fs | Changed setting | New difference | 90% interval on the shift |
| --- | ---: | --- | ---: | ---: |
| 32 | −0.00065 | 16 pitches, 1.25 fs | −0.00781 | −0.01758 to +0.00130 |
| 48 | −0.00043 | 48 pitches, 5 fs | −0.00651 | −0.02214 to +0.00564 |

Both shifts were negative. Both intervals on the shift include zero. On the main sample the self-play seeds installed 88, 86 and 88 replacements. At 5 fs, 11, 9 and 9 of these replacements scored worse than the draft. Keeping an apparent improvement at the screening step could therefore hurt.

The Spark checked 21,440 distinct launches on the main grid, 1,760 on the finer grid and 2,656 in endurance. The [score reconstruction](../scripts/workshop/rebuild_report.py) reproduced the same report in two passes over the saved simulations.

### When did cutting a tooth help?

Comparing the physical pairs before applying the decision rule isolates the driver tooth changes at each mounting. At 5 fs the D cut beat C at 98 sites, lost at 94 and tied at 192. Both gave 29 complete passes. F beat E at 181 sites, lost at 54 and tied at 149. Its score gain was 0.05697 with a paired 90% interval of +0.04053 to +0.07299. It increased complete passes from 21 to 36. But on steady torque from rest, the same cut gained 22.14 percentage points forward and **lost 11.72 points in reverse**. Reporting both directions matters even when the average improves.

## How much better was the best rule?

The [simultaneous comparisons](../reports/rebuild-controls.json) account for checking four rules on two measures. The rule using the nearest training installations led the four on both. The difference in score, self-play minus the best of these rules, was −0.01910 with a simultaneous interval of −0.04061 to +0.00107. The difference in all-eight success was −3.30 percentage points with an interval of −7.03 to +0.26 points. The rule won on the sample. Both adjusted intervals reach zero.

With the first training seed, the two policies installed different machines at 103 sites. They had different pass patterns at 86. For steady torque in reverse from rest, the model alone passed 21 starts and the rule alone passed 13. The rule did better on the other three steady-torque starts. Here are the first disagreements in each direction on that reverse start, selected as [planned](#compare-with-the-strongest-simple-rule).

| Installation | Self-play | Nearby installations | Result on that reverse start |
| --- | --- | --- | --- |
| `test.0074` | C, 6 of 8 | Draft, 6 of 8 | C passed. The draft instead passed forward from rest. |
| `test.0020` | C, 7 of 8 | B, 8 of 8 | Only B passed. This single start made the difference for the all-eight requirement. |

Try this in the [offline replay](../examples/assembly/rebuild.html). Pick **Site 20**, **Self-play**, seed **2731503**, grade **5 fs · 16 pitches** and **start 7**. Leave the feedback unchanged. Switch the design rule to **Nearest sites** to see B clear the last start that C missed. At **Site 74**, watch which starts change even though the total stays at six. Use the kept machine in the grade for both comparisons.

The Spark reproduced all 32 starts for these four machines in separate runs. The frozen measurements, launch settings and [commands for replay](#compare-with-the-strongest-simple-rule) are the same as for the full panel.

## Compare work at the brake

Take the total brake work divided by total supply on starts that **both** methods passed. The [work comparison](../reports/rebuild-work.json) reports this fraction for each drive separately. It accounts for changes in stored energy. It describes the specified rigid model over 16 pitches. Unmodeled material losses could change the fraction.

| Pair at 5 fs | Drive | Shared successes / starts | First | Second |
| --- | --- | ---: | ---: | ---: |
| Self-play and supervision | Prescribed speed | 4,506 / 4,608 | 68.899% | 68.913% |
| Self-play and supervision | Steady torque | 2,356 / 4,608 | 98.939% | 98.934% |
| Self-play and nearest installations | Prescribed speed | 4,477 / 4,608 | 68.917% | 68.088% |
| Self-play and nearest installations | Steady torque | 2,261 / 4,608 | 98.983% | 99.002% |
| Tooth edit F and original E | Prescribed speed | 1,161 / 1,536 | 65.613% | 61.587% |
| Tooth edit F and original E | Steady torque | 512 / 1,536 | 99.287% | 99.234% |

The first four rows count a start once per paired seed. The physical comparison counts it once. Each row uses a different set of successes. For example, the steady-torque work comparison of F and E covers only one third of their starts, leaving the [reverse-start losses](#when-did-cutting-a-tooth-help) out of the fraction. High work fractions on survivors can coexist with frequent failures.
