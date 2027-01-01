# What can a second bridge buy?

Two carbon paths can help each other carry a load. Changing both can also redirect stress in a way neither edit predicts alone. Can a model trained on drawings with **one** restoration propose a better support structure with **two**?

Take the same 16-tooth gear and driver as [Restored Paths](restored-paths.md). Remove six paths from the wheel and restore two others. Keep the teeth and hub fixed. Choose the eight paths all at once. There are three sizes of edit. Even the smallest saving leaves the pair lighter than [Move 42](trim-exchange.md), which weighs 122,294.479 Da.

| Fewer carbons | Fewer hydrogens | Fewer carbon bonds | Pair mass, Da | Ways to make six cuts | Ways to include two restorations |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 8 | 28 | 122,094.239 | 842 | 100,043 |
| 20 | 8 | 36 | 122,046.195 | 5,605 | 551,946 |
| 24 | 8 | 44 | **121,998.151** | 16,097 | 1,772,033 |

These counts cover the [programs](../src/atompile/two_bridges.py) allowed by the carbon graph. Each specifies six increasing removal numbers from 0 to 19 and two increasing restoration numbers from 0 to 76. Internally we add 20 to restoration numbers to index a single list of 97 paths. Reject paths that overlap or share a carbon bond. A full drawing must also pass the geometry checks, including hydrogen clearance, coordination, connectivity and balance. Each cut removes more than one carbon. The same pair of repairs can be available on many wheels.

[Evolving Paths](evolving-paths.md) makes a different comparison at 121,998.151 Da. It changes the surface repeatedly and allows each new opening to reveal another move.

[Inspect the nominations](../site/README.md#six-cuts-two-bridges) in the offline gallery. Zoom in on a bridge, change the direction of torque and locate the two paths whose joint effect differs most from the sum of the separate effects. Each drawing includes an image export and its actual coordinates.

## How much does an interaction matter?

The [elasticity calculation](../src/nanollm/workshop/two_bridges.py) holds the hub and applies torque on each of four rim diameters. To estimate the change in twist, divide the original stiffness by the changed stiffness and subtract one. A result of 0.02 means two percent more twist. Keep opposite signs separate when using the original signed twists.

1. For each of the 97 edits, solve the changed carbon network in isolation. Sum the eight individual changes for a first estimate.
2. For each of the 4,612 compatible pairs, solve the network again with both changes. Subtract both individual contributions. Add one such correction for each of the 28 pairs in a drawing for a second estimate.
3. Bound the resulting ratio between one quarter and four. Estimate the margin to the nearer edge of the 20–40 millidegree band. The worst of eight signed margins is the score.

For example, if two removals individually increase twist by 1% and 2% but together increase it by 5%, their interaction adds two percentage points. The approximation can miss changes that depend on three or more edits.

An isolated removal can unbalance a wheel. A second edit on the other side can restore balance. We keep carbon-network terms for these intermediate states, record the reason a complete geometry fails and check each *finished* drawing independently. A missing solve contributes zero for the affected term and prevents its use in an interaction. This makes the approximation defined even when a response cannot be estimated.

## How does a wheel qualify?

The [primary test](../configs/two-bridges.json) gives the self-play ensemble one proposal at 121,998.151 Da. It must resolve, pass all eight signed tests and return after unloading at 1,070 pN nm. The test uses the same single-step AIREBO procedure as [Four Cuts](four-cuts.md). Success at one of the heavier masses will be reported separately. The design method cannot see a solved eight-path proposal before committing to a shortlist. The earlier edit measurements, a search with several elastic solves and the final force tests have different costs.

These tests measure how an isolated wheel bends. The driver counts toward mass but does not push the gear during this test.

## Where does adding two estimates fail?

Cut paths 6 and 7. On diameter 37 their individual effects add up to **4.729% more twist** than the parent. The [joint spring calculation](../reports/bridge-interactions.json) gives **7.851% more**. This drawing cleared the geometry checks. In another eligible drawing, removing path 1 and restoring path 4 changed diameter 04 by **1.759%**. Adding their separate responses predicted **4.195%**.

For each pair we took the largest absolute difference on the four diameters. Express the difference in percentage points of parent twist. The counts include geometry failures at this intermediate step.

| Edits together | Pairs | Geometry accepted | Difference ≥ 0.1 point | Largest difference, points |
| --- | ---: | ---: | ---: | ---: |
| Two removals | 185 | 101 | 85 | 3.454 |
| Remove and restore | 1,501 | 954 | 88 | 2.436 |
| Two restorations | 2,926 | 2,196 | 29 | 0.413 |
| Total | 4,612 | 3,251 | 202 | 3.454 |

The median difference was just 0.000031 point. The largest came from cuts 5 and 9 on an unbalanced wheel. The two traversals agreed on all 97 singles and all 4,612 pairs, including the 1,323 intermediate shapes that failed balance and the 55 with converging hydrogen caps. All network solves returned values. Whether the corrections improve the choice of a complete eight-path design remains a separate question.

## Rebuild the interaction table

Use the [project environment](../AGENTS.md#checks) with the machine files installed. The first pass solves directly on the carbon graph. The reverse pass uses the complete capped drawing wherever geometry permits and solves the carbon graph again elsewhere. Every record must repeat at the stored precision. Both passes use the same elastic model.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tool=scripts/workshop/two_bridges.py
python "$tool" inputs
for step in measure repeat verify
do
    python "$tool" "$step" --root runs/two-bridges
done
```

Run `record` before `verify` for a new table. Run `check --sha256` with the SHA-256 of the table to reproduce all terms, all three ordered search spaces and their digests without solving the networks.

## Learn a correction shared by complete drawings

Scoring two million long prompts would be expensive. Instead, we describe each *pair of edits* to GPT-OSS-120B once. It gets positions, carbon counts, energy changes and the estimated twist changes in four directions. Two outputs tell us whether to use both edits and which diameter is most likely to miss its target.

The [game](../configs/bridge-game.json) uses all 1,686 compatible pairs containing at least one cut. The 2,926 possible pairs of restorations have no counterpart in single-restoration training. We include their mechanical contributions only. Some of the other 1,686 pairs may also never occur in training. We count them.

| Contribution to one drawing | Train on five cuts and one restoration | Search six cuts and two restorations |
| --- | ---: | ---: |
| Individual mechanical changes | 6 | 8 |
| Interactions between cuts | 10 | 15 |
| Interactions between a cut and a restoration | 5 | 12 |
| Interactions between restorations | 0 | 1 |
| Interactions the model scores | 15 | 27 |

### What does the model learn?

The first designer starts with the estimated worst margin from the pair calculation, divided by 0.25 millidegrees. Its opponent starts with the four negative estimated directional margins on the same scale. Use an independent rank-16 adapter for each role. A designer reads the logit for A minus the logit for B. Its opponent reads the four digit logits. Subtract the original model’s scores, divide by two, apply the hyperbolic tangent, then average over the pairs in one drawing and multiply by two. This correction can change a score by at most two units.

Each training step pits groups of four drawings against one another using the [Paired Supports payoff](paired-supports.md#verify-the-game). Each player starts with 20 complete updates of supervision. Fixed-opponent training and self-play then each start from that checkpoint and take 20 more updates. Alternate between matching drawings with similar estimated margins and shuffling the entire training set. Give every eligible drawing one place per step, dropping at most three to finish complete groups. Exclude no drawing for a weak or missing response.

The [loss](../src/nanollm/workshop/bridge_loss.py) uses a complete table of scores for all 1,686 interactions. It collects one derivative per score even when hundreds of drawings use that interaction. The [independent calculation](../src/atompile/bridge_game.py) sums the contributions over all those drawings and differentiates the bounded correction. Ten repeated prompts fill the final batch and receive zero gradient.

### What would count as useful transfer?

At each mass compare the first admissible drawing against the original model, the supervised and fixed-opponent designers, two mechanical estimates, the energy rule and ridge regression. Ridge fits a residual using the same pair indicators and all the training outcomes. It tests whether learning a separate coefficient for each pair is enough. Rankings include every compatible program. Check complete geometry in rank order and retain the first eight valid drawings. Report how many attempts this took.

Give the self-play and pair estimate methods a second, separate budget of eight spring solves each. Measure the best on each list under the force field. Also reserve 1,024 valid programs at each mass, chosen by a fixed shuffle independently of rankings. Score the policies on groups of four from this sample. These are new combinations of familiar sites on the same parent.

## Prepare the shared prompts

Each [model input](../src/nanollm/workshop/bridge_prompts.py) occupies 301 tokens before padding to 384. The two edits carry signed carbon counts and energy changes, their own four twist changes, and the four changes that can be attributed to their interaction. Changes in twist are in parts per million, rounded to integers and limited to 999,999 in magnitude in the prompt alone. The model gets the parent’s measured twists. It receives no completed eight-path response.

The [prompt verification](../reports/bridge-tokens.json) found 1,686 distinct prompts. The last group contains 150 interactions and ten repeats. Both traversals gave identical encodings for 1,696 rows and 510,496 tokens before right padding. Appending each allowed letter or digit preserved the prefix and added exactly one token at the corresponding readout.

With `INTERACTIONS` set to the digest of the interaction table and `TRAINING` set to the digest of the [single-restoration inventory](restored-paths.md), verify the training groups and prompt receipt separately.

```sh
python scripts/workshop/bridge_game.py verify --interactions "$INTERACTIONS" --training "$TRAINING"
python scripts/workshop/bridge_tokens.py verify --interactions "$INTERACTIONS" --checkpoints "$CHECKPOINTS"
```

Use `record` before `verify` for a fresh build. The input verification checks that every permitted response appends exactly one token at the intended position, then reconstructs the context groups in reverse order.

## One update over all drawings

Both players see the same frozen prefix of GPT-OSS-120B. Each trains 331,776 parameters in attention projections of the last decoder block. A designer uses the two letter scores at the first blank. A challenger uses the four digit scores at the second blank. The letter stays blank even when scoring the digit.

One pass uses 106 batches of 16 prompts. The program differentiates the game over the whole table, including all the drawings that share a given pair. It then runs each batch again, requires every score to match and sends the derivatives through the model. The two gradients accumulate separately. Each player takes one AdamW step after the last batch. The ten duplicate rows used for padding must have exactly zero gradient.

For each of three seeds the same 20 supervised updates start two branches. In the fixed branch, both players train against the frozen supervised opponent. The league branch updates against its opponent. The challenger also faces a half-uniform mix of drawings. Both players get fresh optimizers at the split. Training uses the exact expected payoff of the 16 possible outcomes per group of four. A CPU audit recomputes objectives and derivatives from all 180 saved tables. It checks orders, starting scores, adapter files and per-step summaries. This checks the learning signal at the output layer. It does not independently retrain the transformer.

```sh
export STUDY=$(sha256sum reports/bridge-game.json | cut -d' ' -f1)
export TOKENS=$(sha256sum reports/bridge-tokens.json | cut -d' ' -f1)
set -- --checkpoints "$CHECKPOINTS" --study "$STUDY" --tokens "$TOKENS" \
    --output runs/bridge-players --scores runs/bridge-scores
python scripts/workshop/bridge_audit.py preflight "$@"
python scripts/workshop/bridge_fit.py "$@"
python scripts/workshop/bridge_audit.py verify "$@"
```

Use the CUDA environment from [the training notes](../AGENTS.md#checks). Keep the two output directories separate and retain both for replay. For a fresh receipt, run `record` before `verify`. Restarting an interrupted fit checks completed stages and loads them again.

## What a prediction contains

For each of the 1,696 contexts we save six model scores, the two letters and four digits, from each of 19 players. These 193,344 values include padding and the extra outputs that do not affect a player’s role. The compact archive encodes little-endian float32 matrices as base64. Its five groups contain 384, 384, 384, 384 and 160 rows. The [portable reader](../src/atompile/bridge_choices.py) reconstructs the native table and nine pairs of trained players. It checks the SHA-256 of each assembled table against the score digest recorded at the end of training.

Each fresh GPU pass rebuilds the frozen activations. The second pass reverses both the order of the five groups and the order of the players, retaining the same batches inside a group. Both passes must match exactly and use the same prefixes as training. The held-out test is the ranking of new combinations of paths. The model has already seen the interaction prompts.

```sh
export FIT=$(sha256sum reports/bridge-fit.json | cut -d' ' -f1)
for phase in predict repeat verify
do
    python scripts/workshop/bridge_choices.py "$phase" --study "$STUDY" --fit "$FIT" \
        --models runs/bridge-players --output runs/bridge-readouts --checkpoints "$CHECKPOINTS"
done
```

Use `record` before `verify` to create a fresh prediction receipt. With the recorded files alone run `check --study "$STUDY" --players "$PLAYERS"`, where `PLAYERS` is the digest of `reports/bridge-players.json`.

## Count every attempted design

The [ranker](../src/atompile/bridge_search.py) evaluates all programs at each mass before calling the [geometry check](../src/nanollm/workshop/bridge_search.py). It ranks higher scores first. Exact ties go to the smaller zero-based program number in the published lexicographic list. Ties in an attack go to the first of `04`, `15`, `26` and `37`.

| Method | Design score | Axis selected |
| --- | --- | --- |
| Gain | Sum of the signed rounded strain-energy changes, in ppm | No directional prediction |
| Single or pair | Lowest directional margin from that mechanical estimate | Lowest margin |
| Ridge | Lowest corrected directional margin | Lowest corrected margin |
| Native | Mean A minus B logit over 27 pairs | Highest mean digit logit |
| Supervised, fixed or league | Worst estimated pair margin on the game scale, plus the learned design correction | Highest negative scaled margin plus its learned correction |

The two mechanical estimates keep the full angular margins. The learned corrections and ridge start from the pair estimate clipped to ±10 millidegrees. Ridge uses the four residuals on every training drawing with a penalty of 32 and no intercept. Each drawing has 15 indicators. On a new drawing sum the 27 applicable coefficients and multiply by 15/27, without changing the mechanical term. The archive includes the coefficients so that a reader can check the normal equations and replay the rankings without relying on an identical linear algebra backend.

Store margins in 10⁻⁸ millidegrees. For logit scores, multiply by 10⁸ and round to nearest with ties to even. Ensemble the three learned corrections before rounding. Every method pays for all its own geometry checks, including rejected attempts, until it has eight valid proposals. A repeated program need only be built once. Charge both methods if both ask for it.

For the independent sample, sort all programs at each mass by the SHA-256 of `bridge-game-1/sample/{saving}/{index}` as ASCII, without zero padding or a trailing newline. Take the first 1,024 passing geometry checks in that order. The sampling rule uses neither training outcomes nor prediction scores. A sampled drawing can also appear in one or more shortlists. Preserve its order for the groups of four. Store the forecasts before any eight-path spring solves.

```sh
export PLAYERS=$(sha256sum reports/bridge-players.json | cut -d' ' -f1)
tool=scripts/workshop/bridge_search.py
python "$tool" verify --study "$STUDY" --players "$PLAYERS"
export PICKS=$(sha256sum reports/bridge-choices.json | cut -d' ' -f1)
python "$tool" check --picks "$PICKS"
```

For a fresh build, use `record` before `verify`. These runs rebuild geometry and fit ridge independently using ranking chunks of 8,192 and 3,119 programs. The portable `check` repeats the ranking with recorded geometry decisions. The claims file stores all attempted geometry decisions, shortlist and sample indices, plus the complete designer scores and axis predictions for each drawing to be measured.

## How the spring ballot is scored

After publishing predictions, solve one carbon network with all eight edits applied to each distinct drawing. For the reverse pass, rebuild vacancies with both restorations first and use the bare carbon graph. Check that the carbon positions match those of the capped wheel exactly. All four directional stiffnesses and their derived margins must repeat at stored precision. This is a repeat on the same machine using the same harmonic model.

Each group of four sampled programs gets a single choice per designer. Break a tie by lower program index. Score the lowest margin over the four axes in 10⁻⁸ millidegrees, clipped to ±10 millidegrees. Regret is the difference between the best margin in that group and the chosen margin. Any tied optimum earns credit. The challenger receives credit for naming any axis tied for worst, on every drawing. A missing solve receives −10 on all four axes. The resolved-only challenge counts exclude those automatic ties. Report uniform random expectations and paired better, equal and worse counts against the league designer.

The [force ballot](../src/atompile/bridge_screen.py) always keeps each of the eight methods’ first valid proposals, even if a spring solve fails. For the two additional proposals per mass, give the pair and league methods eight solves each. Among resolved proposals use the largest worst signed margin at stored physical precision, breaking ties by earlier nomination. If no solve resolves, keep the first. Deduplicate for simulation only. The main test remains the league’s **first** nomination with 24 carbons saved.

```sh
tool=scripts/workshop/bridge_screen.py
for step in inputs measure repeat verify
do
    python "$tool" "$step" --root runs/bridge-screen --picks "$PICKS"
done
export SCREEN=$(sha256sum reports/bridge-screen.json | cut -d' ' -f1)
python "$tool" check --sha256 "$SCREEN"
```

Run `record` before `verify` if creating new receipts. The final check recomputes margins, selections, challenger scores and force nominations directly from the archived elastic results.

## Which proposals pass the force test?

There are ten nominations per mass. Eight come from a single proposal each and two from the additional eight-solve searches. The [runner](../scripts/workshop/bridge_forces.py) rechecks the cap positions, body, original driver, outside surface, mass, spring response and common torque fixture. It tests each distinct drawing once in each traversal. If several methods request the same wheel, they receive the same result.

Use the [Four Cuts force environment](four-cuts.md) with the recorded LAMMPS library, potential and fields. Each wheel starts from an unloaded minimum. Each of the eight signed loads starts from that common reference and has its own release. A failed relaxation cannot earn credit. Failed and unresolved directions stay in the denominator.

```sh
tool=scripts/workshop/bridge_forces.py
for step in inputs measure repeat verify
do
    python "$tool" "$step" --root runs/bridge-forces --screen "$SCREEN" --workers 2
done
python "$tool" check --screen "$SCREEN"
```

Use `record` before `verify` for a fresh run. Both passes must give the same saved coordinates, forces and decisions. The last command uses the archived measurements without starting LAMMPS. First-try and additional-search scores stay separate, including for the same mass.

## Explore the two-bridge designs

[Bridge Search on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/bridge-search) contains all 2,424,022 programs and their supporting tables. The checked manifest SHA-256 is [`5f5df914aadff3c3a5b47efd33b397eb7c335812d164634a3eb76b7c90a0d132`](https://huggingface.co/datasets/nicktitterton/atompile/blob/a767ff1f28ec86607392efecdb2b1390a413c6b6/manifest.json). The complete download includes answers. Use individual program splits to keep outcomes separate.

The [portable reader](../src/atompile/bridge_drawings.py) addresses a drawing by the number of carbons removed and its zero-based index within that budget. The eight stored bytes describe **six removals and two restorations**. The restoration IDs start at zero. The gear ID `b24-0000000` means the first program in the 24-carbon group. A program can satisfy the path rules and still fail balance or hydrogen clearance.

To try the programs once the tables are available, run this from the checkout.

```sh
export PYTHONPATH=src
python scripts/download_tables.py bridge-search --table programs minus24 --limit-mb 5
```

```python
from atompile import bridge_drawings as bridges

db = bridges.evidence("artifacts/tables/bridge-search")
print(bridges.program(db, 24, 0))
for block in bridges.programs(db, 24, offset=250, take=5):
    print(block)
```

Only `programs` is needed to read the codes. The Spark wrote all three program tables to compressed Parquet in memory and read them back. The 2,424,022 programs occupied 19,392,176 bytes of raw indices. The recovered program lists matched all three registered SHA-256 digests.

### Reconstruct a checked gear

The four geometry tables below include which drawings were inspected, so save your own ranking before opening them for a blind search. A missing inspection is an untested program. A failed inspection carries a reason. A successful inspection does not imply a stiffness or force pass.

```sh
python scripts/download_tables.py bridge-search --limit-mb 16 \
    --table rotors geometry --table cuts geometry \
    --table paths geometry --table inspections geometry
```

```python
from atompile import bridge_drawings as bridges

lab = bridges.library(bridges.evidence("artifacts/tables/bridge-search"))
name = next(k for k, row in lab.checked.items() if row["status"] == "eligible")
driver, wheel = lab.build(name)
print(name, wheel.signature(), (driver.mass_mDa + wheel.mass_mDa) / 1000)
print(wheel.numbers[:8], wheel.xyz[:8], wheel.bonds[:8])
```

Each rotor has its own local coordinate frame. Positions use angstroms, atom numbers identify carbon or hydrogen and bonds use zero-based endpoints. Rebuilding the caps on a selected wheel takes no network solve.

### Check the published search

Download the entire edition for the [independent replay](../src/atompile/bridge_replay.py). This verification uses the recorded geometry verdicts and simultaneous spring results. It refits no adapters and runs no new elastic or force calculations. It checks the coefficients against the ridge equations, recomputes the scores and rankings, replays the sample and shortlists, rebuilds the force-test wheels and grades the recorded signed trials. Give NumPy one worker. The complete ranking can take several minutes.

```sh
python scripts/download_experiments.py bridge-search
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from atompile import bridge_drawings as b; print(b.replay(b.evidence("artifacts/experiments/bridge-search")))'
```

The edition reuses every six-path example as potential training material. Treat its players as exposed to the complete earlier [Support Repairs](paired-supports.md) benchmark. The proposed transfer test holds out eight-path combinations on the same parent. The [builder](../src/nanollm/workshop/bridge_archive.py) needs every earlier receipt listed in the reader, including signed force results.


## Use the bridge players

Download [Bridge Players](https://huggingface.co/nicktitterton/nanollm/tree/bridge-players) to score your own menu of compatible drawings. The verified model manifest SHA-256 is [`1047c6abe1bc9131a879300ef568755813bbf34155285f5f62cab884fdfa835f`](https://huggingface.co/nicktitterton/nanollm/blob/bf86b2d9210b075f56fc2378d86813cca670f7a6/manifest.json).

```sh
python scripts/download_experiments.py bridge-players
```

Start with the first four programs from the lightest budget. The [command](../scripts/workshop/try_bridges.py) uses 27 learned interaction terms per eight-path program. The physics estimate also includes the restoration pair. A new combination of edits can reuse previously calculated model outputs because the players only see one pair at a time.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_bridges.py
python "$tool" --print-menu 24 > menu.json
python "$tool" --request menu.json
python "$tool" --request menu.json --policy supervised --seed 828031
python "$tool" --request menu.json --policy native
```

Edit `menu.json` to compare up to 128 distinct programs. The `level` is the net saving in carbon atoms. Every member of `programs` holds six ascending removal indices, then two ascending restoration indices. Keep the mass fixed within a menu. A compatible program may still have an invalid geometry. Check the caps, connectivity and balance before using any proposal.

The player gives the **zero-based index** of its choice, the full preference order, per-program scores and its prediction of the weakest diameter for each program. Each diameter joins two opposite sectors. For example, `04` joins sectors 0 and 4. Larger scores win. A tie goes to the lexicographically first program, even after reordering the menu. Scores are for ranking within one policy. Divide `pair_margins` by 10⁸ to read the four physical estimates in millidegrees.

The default `league` method averages the self-play corrections from three seeds. Use `fixed` for the fixed-opponent comparison. The [reader](../src/atompile/bridge_duel.py) uses the same preference and axis formulas as the full ranking. The CPU version needs the saved readouts and no copy of GPT-OSS.

To recompute the model outputs on the Spark, set `CHECKPOINTS` to the folder holding the pinned base. The [live reader](../src/nanollm/workshop/bridge_duel.py) preserves the original positions within a batch of 16 prompts. It runs only the batches touched by the request and verifies every freshly calculated score against the stored values. A different inference stack can fail exact agreement.

```sh
python "$tool" --request menu.json --live --checkpoints "$CHECKPOINTS"
```


### Export your fitted weights

Run these commands after the [dataset build](../scripts/workshop/pack_bridges.py) in a fresh checkout with your training and readout directories. Set `DATA_PIN` to the dataset manifest digest. Save the published reports elsewhere if you need them. The export and replay commands require new destinations for their receipts.

```sh
exporter=scripts/workshop/export_bridge_players.py
python "$exporter" build --models runs/bridge-players \
    --predictions runs/bridge-readouts --manifest "$DATA_PIN"
model_pin=$(python -c 'import json; print(json.load(open("reports/bridge-players-export.json"))["model"]["sha256"])')
python "$exporter" audit --checkpoints "$CHECKPOINTS" --model-sha256 "$model_pin"
for step in record verify
do
    python scripts/workshop/replay_bridge_players.py --checkpoints "$CHECKPOINTS" \
        --model-sha256 "$model_pin" --"$step" runs/bridge-replay.json
done
```

The audit opens each adapter with PEFT, checks the learned linear maps and reconstructs the first-ranked choices from short menus at all three masses. The GPU replay recomputes all 193,344 readouts, including the ten padding contexts per player, before checking them against the archive. Neither operation remeasures stiffness.

## Transfer training set

The [training receipt](../reports/bridge-game.json) fixes 10,859 complete six-path drawings, all with a solved margin on each of the four diameters. Each grouping has 2,714 sets of four with three drawings left over. The record includes the exact batch digests for each seed and branch. Of the 1,686 prompted interactions, 172 never occur in an eligible training program. The model gets no direct feedback on those combinations.

These labels come from the [single-restoration scan](restored-paths.md#what-did-the-spring-search-find). Even though all 10,859 drawings miss the estimated band, their margins differ. Training can use those differences. Only a separate check on complete eight-path proposals can tell us whether any of them passes.

## What the training run covered

The [Spark run](../reports/bridge-fit.json) took 6319.2 seconds. It saved 18 GPT-OSS-120B adapters across two roles, three seeds and three settings. Each role took 180 optimization steps across the nine runs. The two players shared 488,520 groups of four programs, or 1,954,080 presentations including repeats. Those presentations reuse the same 10,859 six-path drawings.

The independent CPU replay checked the objective and its derivatives on all 180 steps. The largest absolute discrepancies were `1.865e-14` for the reported quantities and `5.889e-11` for the gradients. This checks the training calculation. The transfer question requires new eight-path drawings.

## Repeated model scores

The [19 sets of scores](../reports/bridge-players.json) matched on all **193,344 float32 values** in forward and reverse order on one Spark. The five groups took 1,440.43 and 1,453.33 seconds in total on the two passes. These times cover activation and prediction work inside the groups. The [compressed matrices](../reports/bridge-logits.json.gz) include the 10 padding rows for each player. The ranker excludes those rows.

These are predictions about pairs of edits. They contain no observations of a complete eight-path wheel. We froze the scores before ranking the 2,424,022 candidate programs.

## Which designs made the shortlist?

We ranked all 2,424,022 programs with each of the 17 policies before testing any complete eight-path wheel. The [first choices](../reports/bridge-choices.json) and [full shortlists](../reports/bridge-rankings.json.gz) include geometry decisions and the predictions for every drawing selected for a spring solve. Program numbers start at zero within a mass.

| Carbon atoms saved | Programs | Geometries checked | First valid self-play choice | Rank before geometry checks | Shared with pair estimate in best eight |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 100,043 | 5,505 | 56,619 | 7 | 7 |
| 20 | 551,946 | 5,085 | 223,561 | 1 | 7 |
| 24 | 1,772,033 | 4,589 | 1,407,924 | 1 | 8 |

Of 15,179 distinct geometry checks, 11,646 exceeded the imbalance limit and 369 had converging caps. We selected 3,164 different wheels. The independent sample accounts for 3,072. Four of the 96 distinct shortlisted designs also appear in that sample. The checks are selective, so these counts cannot estimate eligibility across the complete search space.

At **121,998.151 Da**, the league, fixed opponent and supervised ensembles all chose removals `4 10 13 14 15 18` and restorations `13 38`. Removal and restoration indices refer to separate lists. The pair estimate put program 48,021 first. At this mass the estimate and those ensembles put the same eight eligible designs on their shortlists. They disagree on which comes first. Even a successful first choice here would leave the question of a specific self-play benefit open. The primary test still uses the league's first choice. The independent sample provides a separate comparison on many more decisions.

## Which choices survive a full spring calculation?

[All 3,164 measurements](../reports/bridge-screen.json) resolved and the [recorded responses](../reports/bridge-sample.json.gz) matched exactly in the second traversal on the Spark. None put all eight estimated twists inside 20–40 millidegrees.

On the independent sample each designer picked one of four equally heavy drawings. The challenger had to name the diameter nearest failure on each drawing. The gap below is the difference in worst signed margin between a designer's choice and the best available drawing. It is averaged over all 768 choices in millidegrees. Higher counts and smaller gaps are better.

| Selection rule | Best of four, out of 768 | Mean gap, millidegrees | Weakest diameter, out of 3,072 |
| --- | ---: | ---: | ---: |
| Uniform random, expectation | 192 | — | 768 |
| GPT-OSS native digit scores | 221 | 0.798556 | 0 |
| Individual edits | 498 | 0.175005 | 2,613 |
| Pair estimate | 725 | 0.005125 | 3,037 |
| Ridge regression | **736** | **0.002907** | **3,049** |
| Supervised GPT-OSS | 729 | 0.004333 | 3,041 |
| Against a fixed opponent | 728 | 0.004385 | 3,039 |
| Self-play GPT-OSS | 728 | 0.004385 | 3,039 |

The native digit rule always chose diameter 04. The weakest diameter was 26 on 2,058 drawings and 37 on 1,014. Always choosing 26 would already get 67% right on this sample. The native rule reads the model's pair scores with no elastic estimate. It does not measure performance on an ordinary language question.

Self-play picked the same 768 designs as the fixed-opponent ensemble. Compared with ridge, self-play found a better margin twice, a worse one ten times and the same margin on 756 choices. The two choices can be very close on this scale. For example, at 121,998.151 Da the self-play shortlist began with program 1,407,924, which missed by 1.17889 millidegrees. Solving all eight shortlisted drawings improved the miss to 1.14672, with program 48,021. The pair estimator and ridge chose that one immediately.

The **13 distinct force nominations** include four drawings at each heavier mass and five at the lightest. Keep 1,407,924 as the primary self-play choice. A spring estimate says nothing about whether a relaxed structure returns to its original configuration. We test the 13 nominees separately under load and after release.

## Choose between equal-mass wheels

Try the [AtomBench exercise](../examples/benchmark/two_bridges.py) with Python 3.11 or later. There are 768 four-way design questions and 3,072 questions about the weakest diameter. Every group of four has the same mass. The questions use the independent sample from the search. The two roles reuse the same drawings.

```sh
export PYTHONPATH=src
example=examples/benchmark/two_bridges.py
python "$example" show design 0
python "$example" show challenge 0
python "$example" export design runs/bridge-design
python "$example" export challenge runs/bridge-challenge
```

Give a model one line of `questions.jsonl` at a time. Each prompt includes the eight path markers for each drawing and the mechanical estimates from singles and pairs. It omits whole-wheel measurements, published selections, player predictions and site numbers. The trained policies use a separate interaction representation. Their saved choices are references for the same physical questions. They do not generate these JSON replies.

For either track, reply with the supplied ID and one integer `move` from 0 to 3. In design this identifies a wheel. In challenge it identifies a diameter. Here are examples of the two formats with arbitrary answers. Submit one file per track.

```jsonl
{"id":"bridges-design-0000","move":2}
{"id":"bridges-challenge-0000","move":0}
```

Any duplicated or invalid choice for an ID scores as missing. In design it earns −10 millidegrees with no credit for an optimum. In challenge it receives no hit and a 20 millidegree penalty. Each file can contain up to 4 MiB and 4,096 lines with at most 4,096 bytes per answer. The grader reports unknown IDs and malformed lines separately.

### Replay the measured answers

```sh
python "$example" score design design.jsonl
python "$example" score challenge challenge.jsonl
python "$example" replay design league
python "$example" replay challenge pair
python "$example" verify
```

The last command checks all 17 design methods and 16 challenge methods across three masses, for 99 comparisons with the study. The sample has public answers now. Use it for practice or regression tests. Use new drawings under a frozen protocol for a blind evaluation.

## Did any of the two-bridge wheels qualify?

**No.** On the lightest pair at 121,998.151 Da, the nominated self-play wheel `b24-1407924` passed five of eight directions. Two loads left the wheel outside the return limits. At 37+ it turned **56.636 millidegrees**, well past the 40 millidegree ceiling. Supervised and fixed-opponent designers chose the same wheel.

Of 30 nominations across three masses, 13 identified distinct wheels. Each entry below gives the number of successful signed tests out of eight. Methods in the same row chose identical wheels at all three masses.

| Selection method | 122,094.239 Da | 122,046.195 Da | 121,998.151 Da |
| --- | ---: | ---: | ---: |
| Self-play, fixed opponent or supervised | 5 | 5 | 5 |
| Pair estimate, ridge or either eight-solve search | 5 | 5 | 4 |
| Individual edits | **6** | 4 | 3 |
| Strain energy gain | 2 | 5 | 5 |
| Native GPT-OSS | 4 | 4 | 2 |

The wheel selected by individual edit estimates at the highest mass, `b16-0062920`, returned safely every time. Its only misses came on diameter 26, with 40.822 and 40.808 millidegrees of twist. The lowest mass tells a different story. The eight-solve search traded away a pass but reduced the largest twist from 56.636 to **40.989** millidegrees and recovered after every load. A count of passes can hide how badly a mechanism failed.

Of 104 signed tests, 102 had valid loads and 89 passed the return test. Of those 89, 35 exceeded 40 millidegrees and **54 passed**. One stopped and one unresolved load stayed in the denominator. The spring model put 40 directions inside the band. Two failed the force test, and 16 other directions passed despite an estimated miss.

Both traversals on the Spark reproduced all 219 recorded states. A separate calculation checked all 30 nominations and 104 signed grades. The [results](../reports/two-bridges.json) and [raw states](../reports/two-bridges.json.gz) cover the nominees. We cannot infer a failure rate for all 2,424,022 programs. [Light Drive](light-drive.md) uses the fixed ranking for the next comparison.
