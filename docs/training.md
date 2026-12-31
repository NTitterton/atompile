# Training the designer

The [matched comparison](comparison.md) determines which complete checkpoint to train further. The [initial continuation settings](../configs/continuation.json) predate both supervised results. A subsequent [format experiment](#retaining-valid-outputs) justified one change to the self-play loss before the attention run. Use [the pinned checkpoints](../configs/models.json), [comparison settings](../configs/comparison.json) and [amended continuation settings](../configs/continuation-valid.json) for a repeat. The frozen science inputs retain the original manifest.

[Choose a game](#which-game-should-i-start-with) · [Fit on the Spark](#execution) · [Placement results](#held-out-placement-results) · [First design](#run-one-design-on-the-spark) · [Switch adapters](#change-tasks-without-reloading-gpt-oss) · [CPU replay](#replay-the-proposals-on-a-cpu) · [Force transfer](#transfer-to-two-moving-carbon-systems)

For repairs after a failed launch, [choose a six-token GPT-OSS policy](#which-checkpoint-should-i-start-from-for-a-repair) that matches the drive. The prescribed-speed studies allow two attempts with a simulation between them. The [steady torque test](motor-league.md#did-one-motor-repair-help) allows one. These policies follow the seven v1 adapters below.

## How the seven adapters fit together

One copy of GPT-OSS-120B runs each task. The adapter changes which program the model prefers. For the 15,104-atom example, the network picks two tooth edits and three mounting settings. The [geometry builder](synthesis.md#from-a-request-to-coordinates) uses the CAD models and the cut rules to place the atoms, add hydrogen and reconstruct bonds.

1. **Choose a backbone.** Train an output projection on matched examples for each candidate. Score the same held-out questions over three seeds. GPT-OSS won the [joint objective](comparison.md#result-on-the-spark), while Inkling scored higher on science.
2. **Teach a first proposal.** Train the placement adapter on simulation winners and labeled questions. Freeze most of GPT-OSS and train low-rank changes to the last four attention blocks and output head. Cache the part of the computation that never changes.
3. **Play both sides.** Sample competing decisions for the same brief. Give both players the same disturbances. A challenger wins by the task's scoring rule, which can favor a design with a better worst case. Some games look up previously simulated moves. The [assembly game](synthesis.md#self-play) simulates the sampled programs during learning.
4. **Choose by validation.** Compare the starting checkpoint, supervised fitting and self-play. Keep the best validation checkpoint before measuring held-out performance. For each specialist, start a separate copy of the stated parent and repeat the training and selection steps.

| Adapter | Starts from | Decision |
| --- | --- | --- |
| [Placement](#held-out-placement-results) | Supervised projection | Place two shafts, fit a sleeve or answer a science question |
| [Force](#local-force-study) | Placement | Predict a site's force direction in a local coordinate frame |
| [Revision](revision.md) | Placement | Choose another mounting after a short test |
| [Assembly](synthesis.md) | Placement | Choose two tooth cuts and a mounting in five fields |
| [Library](library.md) | Assembly | Rank 16 complete programs with a prescribed drive speed |
| [Motor](library.md#will-a-real-motor-constraint-change-which-gears-the-model-picks) | Assembly | Rank the same 16 with a torque source and spring support |
| [Commissioning](commission.md) | Placement | Correct the installation of a large gear pair after an eight-pitch reading |

Each adapter includes the learned changes from its parent. Load only the adapter for the current decision. To use several together, see [switching tasks](#change-tasks-without-reloading-gpt-oss) and the [combined designer](revision.md#from-one-drive-brief-to-both-rotors). The parent and specialist can also compete on identical inputs when their available actions agree.

### How much training ran on the Spark?

Each row counts the fitting work for one adapter, including the epochs that came after its validation winner. The selection column gives the phase and epoch of the packaged weights. The parent adapters are counted once.

| Adapter | Selected | Supervised tokens | League tokens | Duels | Optimizer updates |
| --- | --- | ---: | ---: | ---: | ---: |
| Placement | Self-play 4 | 47,102,000 | 23,964,853 | 1,248,768 | 2,709 |
| Force | Supervised 3 | 16,015,092 | 5,010,624 | 262,144 | 823 |
| Assembly | Supervised 5 | 10,865,412 | 804,848 | 12,288 | 432 |
| Revision | Self-play 4 | 29,271,560 | 14,632,244 | 614,400 | 1,172 |
| Library | Self-play 7 | 7,243,608 | 1,609,696 | 98,304 | 328 |
| Motor | Self-play 5 | 7,243,608 | 1,609,696 | 98,304 | 328 |
| Commissioning | Supervised 5 | 291,696 | 291,672 | 12,288 | 96 |
| **All seven** | | **118,032,976** | **47,923,633** | **2,346,496** | **5,888** |

These are **prompt tokens seen in training batches**, including repeats across epochs and resets to previously seen situations. They exclude the initial output projection experiments, caching and evaluation. One prompt can support several duels. The count of games is distinct from both the number of unique designs and the number of physical simulations.

The per-epoch fitting timers sum to 10.14 hours, including waits for the live physics environment during fitting. Downloading data, building simulation tables, loading the backbone, preparing the frozen layer outputs, validation and independent tests took additional time. The full experiment used the existing Spark and Mac. Paid provider charges were $0. Each snapshot's `audit.json` contains its recorded training figures. See [the combined check](#match-model-snapshots-to-atompile) for how the counts are reconciled.

### Which checkpoint should I start from for a repair?

Load **one** of the following adapters on the original GPT-OSS-120B weights. For a given S8–H16 machine and four measured starts, the model outputs a diagnosis and five settings for tooth cuts and mounting. The decoder masks unsupported numbers at each step.

| Experiment | Branch and folder | Evidence and limits |
| --- | --- | --- |
| Imitation baseline | [repair](https://huggingface.co/nicktitterton/nanollm/tree/repair) under `imitation/` | [Supervised training](repair-training.md#what-did-the-supervised-model-learn) on winning edits from prescribed-speed simulator games |
| Prescribed speed, 24 continuous rounds | [repair](https://huggingface.co/nicktitterton/nanollm/tree/repair) at the root | [Two-edit result](repair-training.md#did-self-play-improve-repairs) and an [example of repeating a failed choice](repair-training.md#what-did-the-released-adapter-do-on-a-fresh-request) |
| Prescribed speed, two-round episodes | [repair-reset](https://huggingface.co/nicktitterton/nanollm/tree/repair-reset) | [Improved transfer](repair-training.md#did-short-episodes-improve-repairs-on-a-changed-installation), but a rule using one pair of cuts explained all 96 deployments |
| Steady input torque, 24 continuous rounds | [motor-repair](https://huggingface.co/nicktitterton/nanollm/tree/motor-repair) | [Passed 179 of 384 starts](motor-league.md#did-one-motor-repair-help). Predicted insufficient clearance on every request. Check the fault against the physical readings |

Use the [torque prompt and decoder](motor-league.md#ask-for-a-repair-under-steady-torque) for Motor Repair. Its prompt includes late speed and code 007 covers both ratio and speed. Both drives have training examples you can use without running a model. Export [prescribed-speed examples](rivals.md#train-on-both-gpt-oss-leagues) and [steady-torque examples](motor-league.md#export-measured-repairs-and-preferences) separately.

For prescribed speed, use the [streamed decoder](repair-training.md#export-and-load-the-adapter) on a memory-constrained GPU or attach [PEFT to a fresh Transformers model](repair-training.md#use-an-existing-transformers-model). For CPU work, [play the simulator](repairs.md#make-two-edits-on-a-cpu) or [recover the selected machine](permanent.md#use-the-machine-in-another-study). The last option needs no language model at deployment.

The repair policies have a different input and output format from the seven v1 adapters. [The training plan](../project-design.md#learn-a-repair-and-keep-a-machine) distinguishes policy improvements from the use of a good machine found during search.

## Which game should I start with?

A player is a GPT-OSS-120B adapter and its decision rule. Start with the **measurements available before the move**. An installer who has a failed launch report can use a different player from someone who only knows the shaft positions. The table covers the recent designer and tester games. Each link in the middle column opens the matching branch of [nanoLLM](https://huggingface.co/nicktitterton/nanollm). For the complete collection, including smaller CPU models and earlier policies, use the [download guide](../RELEASE.md#download-the-follow-up-experiments).

| What the designer knows | Action and model branch | What the comparison found |
| --- | --- | --- |
| Shaft offsets, load and six mounting options | [Choose one mounting](https://huggingface.co/nicktitterton/nanollm/tree/shim-players) | On 256 installations, [supervision beat self-play](shims.md). The supervised players applied the same correction everywhere. |
| Eight launch outcomes on the draft as well | [Suggest a revision](https://huggingface.co/nicktitterton/nanollm/tree/rebuild-players) | A [screened retry](rebuild.md) raised the score from 0.407 to 0.438 with self-play. Supervision reached 0.435. |
| Six ways to move carbon without changing mass | [Pick one exchange](https://huggingface.co/nicktitterton/nanollm/tree/sector-players) | [Self-play](sectors.md) passed all eight sectors on 40.0% of decisions. Ridge regression reached 69.5% on the spring test. |
| One exchange per prompt, optionally with two comparisons against the other choices | [Rate six edits separately](https://huggingface.co/nicktitterton/nanollm/tree/ranking-players) | [Individual ratings with counts](edit-ranking.md#did-the-gears-improve) improved the self-play score from 0.503 to 0.602. The largest estimated net gain scored 0.758. |
| Installation and load range | [Specify 16 cuts](https://huggingface.co/nicktitterton/nanollm/tree/pattern-players) | [Self-play](whole-pattern.md#did-self-play-improve-the-complete-gear) reduced worst-load cost by 3.42% relative to supervision. One repeated tooth did better. |
| The draft and measurements for all 48 individual changes | [Combine 16 cuts](https://huggingface.co/nicktitterton/nanollm/tree/combination-players) | All nine [trained designers given ranks](tooth-combinations.md#did-the-120b-designer-use-combinations) followed the independent choices at every position. |
| The same measurements and the resulting combination | [Keep it or revise one tooth](https://huggingface.co/nicktitterton/nanollm/tree/tooth-repairers) | [Guided self-play](one-tooth.md#did-the-training-gain-survive) recovered 5.9% of the possible average improvement. Adding the single changes recovered 34.4%. |
| Legal trades on a drawing, with both ends of every chain in one prompt | [Select two chains](https://huggingface.co/nicktitterton/nanollm/tree/exchange-players) | On 440 held-out drawings, [supervision](open-exchange.md#how-well-did-the-players-transfer) passed all eight spring comparisons on 16.06% of decisions. Self-play passed 5.00% and the simple net estimate passed 73.41%. |
| Independent chain descriptions | [Rate a chain](https://huggingface.co/nicktitterton/nanollm/tree/chain-players) | [Single Chains](single-chains.md) Guided self-play passed 38 of 1,320 trials. The fixed engineering estimate passed 318 of 440 drawings. |
| Optimal opponent or the worst load only | [Try a reply](https://huggingface.co/nicktitterton/nanollm/tree/reply-designers) | [Best Reply](best-reply.md) With the original prompt the designer reduced worst squared torque error by 83.500 (pN nm)² on average against a best reply and by 84.377 with uniform testing. |
| Limited corrections to a physical estimate | [Rate a chain](https://huggingface.co/nicktitterton/nanollm/tree/bounded-players) | [Bounded Chains](bounded-chains.md) Bounded self-play passed 131 of 288 trials and the fixed estimate passed 44 of 96. |
| One-tooth edits with nearby cuts | [Correct an estimate](https://huggingface.co/nicktitterton/nanollm/tree/neighbor-players) | [Neighbor Repairs](neighbor-repairs.md) Self-play gained 1,922 passing starts on 512 fresh drafts. The local estimate alone gained 1,919. Requiring each pass at two finer steps put the estimate ahead by 18. |
| Three tries on the same gear | [Replay the correction](https://huggingface.co/nicktitterton/nanollm/tree/centered-players) | [Repair Paths](three-repairs.md) After three tries the centered ensemble added 867 starts, behind the original model correction at 881 and the local estimate at 886. |
| One-tooth edits after a launch | [Make a repair](https://huggingface.co/nicktitterton/nanollm/tree/start-players) | [Launch Repair](launch-repair.md) The three self-play designers gained 2.479 starts on average after fallback, behind a table at 3.320. |
| Draft, single changes and a fallback from 697 known drawings | [Request one more pair](https://huggingface.co/nicktitterton/nanollm/tree/pair-designers) | In [Pair Trial](pair-trial.md), self-play found 25 more improvements per 480 requests than adding the two changes. The simpler rule recovered more of the available gain, 80.8% versus 77.4%. |

Read scores within each row. Shaft corrections are judged by rigid launches. The material exchanges use springs. The tooth games compare squared torque error on a stationary angular grid. Reused drawings and neighboring load ranges limit how much independent evidence these trials provide.

### Does training the tester help?

**For a whole gear, training against a uniform tester gave the better result in all three seeds.** Relative to stopping after supervision, self-play reduced the mean worst-load cost by 3.42%. The same number of designer updates against uniform loads reduced it by **5.16%**. The choice of comparison changes the conclusion.

We went back through seven published games. Each seed has a supervised designer after four passes and two branches trained for another six. In one branch each of the eight test conditions has the same weight. In the other the opponent learns to emphasize difficult conditions. Both branches keep the worst-case part of the reward. The uniform tester can still teach robustness.

The first five rows use a game score from 0 to 1. **Higher is better.** The last column counts seeds where self-play finished ahead of, tied or trailed the uniform branch. Updates refer to the designer in each branch after supervision.

| Game and inputs | Cases | Updates | Supervised | Uniform | Self-play | Ahead / tied / behind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Shims](shims.md) | 256 | 576 | 0.42285 | 0.42285 | 0.41089 | 0 / 0 / 3 |
| [Rebuild](rebuild.md) | 384 | 528 | 0.43490 | 0.43701 | 0.43793 | 1 / 1 / 1 |
| [Sectors](sectors.md) | 440 | 378 | 0.46956 | 0.48622 | 0.48636 | 1 / 0 / 2 |
| [Edit Ranking, plain](edit-ranking.md) | 335 | 378 | 0.53097 | 0.54975 | 0.56132 | 3 / 0 / 0 |
| Edit Ranking, with counts | 335 | 378 | 0.60124 | 0.60852 | 0.60205 | 2 / 0 / 1 |

Shims and Rebuild use the 5 fs evaluation. Rebuild includes cases where the original machine was retained. The three material tests use the original sectors and the threshold of 2,000 ppm. We include both new Edit Ranking encodings here. Its additional comparison with the existing Sectors adapters reuses a training run.

The next five rows use the mean of each request’s largest squared torque error, in (pN nm)². **Lower is better.** Rankings between games would be misleading. They allow different moves and provide different measurements.

| Game and inputs | Cases | Updates | Supervised | Uniform | Self-play | Ahead / tied / behind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Whole Pattern](whole-pattern.md) | 480 | 384 | 35,734.17 | 33,890.71 | 34,510.53 | 0 / 0 / 3 |
| [Tooth Combinations, physical order](tooth-combinations.md) | 480 | 384 | 34,765.68 | 32,685.77 | 33,626.99 | 0 / 0 / 3 |
| Tooth Combinations, ranked | 480 | 384 | 32,779.33 | 32,779.33 | 32,779.33 | 0 / 3 / 0 |
| [One Tooth, plain](one-tooth.md) | 480 | 384 | 33,111.57 | 32,777.57 | 32,776.73 | 1 / 0 / 2 |
| One Tooth, guided | 480 | 384 | 32,782.53 | 32,707.02 | 32,760.38 | 0 / 0 / 3 |

Across these ten rows, self-play improved on supervision on average eight times. Against a uniform tester it won **8 of the 30 seed comparisons**, tied four and lost 18. Only plain Edit Ranking won all three. Giving that designer the comparison counts helped more than training the tester, and the simple net-gain rule scored 0.758 on the same cases.

We then tried [Pair Trial](pair-trial.md) with the same three seeds and 384 updates per branch. Uniform loads again had the lower average cost. This follow-up has a fallback before any decision and a different payoff. We keep it separate from the ten rows in the [original analysis](../reports/tester-effect.json).

| Game and inputs | Cases | Updates | Supervised | Uniform | Self-play | Ahead / tied / behind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Pair Trial](pair-tables.md) | 480 | 384 | 33,205.65 | 33,193.55 | 33,193.92 | 1 / 0 / 2 |

This is a retrospective diagnostic. Several rows share machines, loads, prompts or supervision. The counts describe the recorded runs and carry no independent-trial confidence interval. Matching updates and examples does not equalize total compute. The learning opponent needs its own gradients. Future comparisons should retain a uniform tester, publish the engineering rule and test the chosen designs on fresh geometries.

Run `python -IS scripts/workshop/tester_effect.py` in the checkout. The [reader](../scripts/workshop/tester_effect.py) verifies the seven original reports, their configurations and all nine training reports, including both views in one Edit Ranking report. It checks update, example and token counts by epoch, plus training order hashes where recorded. The [per-seed results](../reports/tester-effect.json) use seeds 2731503, 2731504 and 2731505 in order. In that file, `direct` means uniform testing and `league` means self-play. Positive paired differences favor self-play in either scoring system.

### Replay one choice before loading weights

With the [training dependencies](#execution) installed, these commands read the saved GPT-OSS scores in a checkout. Both start from the same 49 measurements for test request 16. One chooses all the cuts and the other chooses at most one deviation from the individual winners.

```sh
python scripts/workshop/design_combination.py --index 16 --order ranked --policy league --seed 2731503
python scripts/workshop/repair_tooth.py --index 16 --mode guided --policy league --seed 2731503
```

The ranked designer gives `1010001100003301`. Guided action 22 changes tooth 7, counting from zero, to give `1010001000003301`. The largest squared torque error falls from **27,607.90 to 27,578.12** (pN nm)². Use [One Tooth](repair-tables.md) to compare those choices with the best single repair in hindsight.

```sh
python scripts/download_experiments.py one-tooth
```

```python
from pathlib import Path
from atompile import repair_tables as r

x = r.evidence(Path("artifacts/experiments/one-tooth"), sha256="830100c49fff50fff4c606294679f5d0d010e6a6f046c0976117b51221fcd546")
trial = r.play(x, "test", 16)
for k in [0, 22, trial.best]:
    print(k, r.submit(trial.probe, k), round(float(trial.costs[k].max()), 2))
```

On this request action 37 gets down to 27,288.33. One successful change says little about typical performance. In the full [480-request test](one-tooth.md#did-the-training-gain-survive), the simple additive rule beat guided self-play.

The player scores a restricted set of actions. Keep its vocabulary, site order, role, policy and seed together. A general chat response has no corresponding score in this protocol. For numerical tests without Torch, [score a population](combination-tables.md#score-a-population-on-a-cpu) or [replay every repair](repair-tables.md#read-a-whole-split) from the AtomPile tables. Use the [public practice questions](machine-practice.md) for a comparison on shared tasks.

## Data boundaries

The target is one choice in a constrained geometry language. A legal three-digit token maps to an exact placement of atomistic parts. Mechanical performance is measured separately. The science questions use letters. The policy sees the observation and the program syntax. It never reads a target token, a list of scored candidates, or a simulator's stress table.

| Stage | Supervised | New self-play | Validation | Final test |
| --- | ---: | ---: | ---: | ---: |
| Matched projection | 21,408 | 8,208 for the winner | 2,179 | unused |
| Attention continuation | 51,209 | 13,008 | 2,884 | 4,934 |

The second stage includes the first stage's data. It adds 25,001 training questions, 321 validation questions, eight science test tasks, and the [moving contact experiment](motion.md). All motion briefs for one gear pair stay in its static split. Each training mixture includes full passes over its underlying examples. The self-play sets use independent requests on the training geometries. A player can face the same geometry under different conditions.

The full AtomPile pool is a separate research product. Its geometries, trajectories and electronic data support new tasks. Training uses the frozen subsets documented in the run receipts. The single-token design task does not measure free-form molecular generation.

## Execution

Run in the project root with the simulator tables, both tokenizers and frozen Parquet inputs. The GPU experiments use CUDA Torch with grouped matrix multiplication, native Transformers implementations and local SafeTensors files. The Spark environment uses Python 3.12, Torch 2.12.1+cu130, Triton 3.7.1 and Transformers 5.27.1. Triton needs the development headers for the active Python. Keep the CPU test environment separate. Run a single full checkpoint at a time.

The [direct GPU dependencies](../configs/spark.txt) record the versions used on the GB10, Ubuntu 24.04.5, CPython 3.12.3 and driver 580.196.07. The CPU lock targets a different Torch build. For a fresh GPU environment install the CUDA 13.0 Torch wheel for that platform separately, then install the remaining dependencies from `configs/spark.txt`. This list is a platform-specific record, without transitive hashes. We verified that the installed environment satisfies it offline. Full training needs `Python.h` and the platform's `pyconfig.h` on the compiler include path.

On the project Spark we kept the model interpreter in `.models`, native kernels in the checkout and PEFT in a separate target directory. The exports below use the locally staged headers and PEFT package when present. Omit the header export on a host where Python development headers are already on the standard search path. Keep `HF_HUB_OFFLINE` for evaluation on the local checkpoints.

```sh
. .models/bin/activate
export PYTHONPATH="$PWD/src"
export C_INCLUDE_PATH="$PWD/.local/python-dev/usr/include:$PWD/.local/python-dev/usr/include/python3.12:$PWD/.local/python-dev/usr/include/aarch64-linux-gnu"
export TRITON_CACHE_DIR="$PWD/.local/triton"
PYTHONPATH="$PWD/.local/peft:$PYTHONPATH" python -m pip install --dry-run --no-index -r configs/spark.txt
PYTHONPATH="$PWD/.local/peft:$PYTHONPATH" python -m pip check
sh scripts/build-contacts.sh
```

```sh
export PYTHONPATH=$PWD/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python scripts/models.py inkling gpt-oss --weights --max-gb 86 --reserve-gb 100
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
python scripts/freeze_design.py gear bearing --roles train validation play test
python scripts/freeze_motion.py --roles train validation play test
python scripts/check_checkpoint.py gpt-oss --sizes 1 12 24
python scripts/check_inkling.py
```

Use the exact files under `.local/trial/science` and `.local/trial/extra` for the benchmark. To build a new curriculum, use the generators in `scripts/freeze_science.py` and `scripts/freeze_continuation.py` before training either competitor. A change to the task source, sampling or examples constitutes a new experiment.

```sh
python scripts/encode.py gpt-oss .local/trial/{science,bearing,gear}/{train,validation}.parquet --batch-tokens 12288
python scripts/train_spark.py sft gpt-oss
python scripts/encode.py inkling .local/trial/{science,bearing,gear}/{train,validation}.parquet --batch-tokens 6144
python scripts/train_spark.py sft inkling
python scripts/train_spark.py select
```

The braces in these commands require Bash or Zsh. Record the actual batch widths used for each file. Grouped expert arithmetic can change with the batch shape. Comparison uses the same text and targets, each model's own tokenizer and the same constrained action language. Set `winner` to the winner from `reports/comparison.json` and `width` to its token budget.

The strict repeated-prefix probe in `scripts/check_checkpoint.py` [failed for Inkling](../reports/prefix-inkling.json). Even identical full strings in different batch slots differed. [A second probe](../reports/inkling-mask.json) located the first discrepancy in the first expert layer and measured zero attention to later positions at all 48 layer executions. Two prefix lengths also had zero gradient to later input embeddings and the other batch row. These probes support the use of prompt-only features with a fixed layout. They cannot establish that all possible batch arrangements will agree.

```sh
python scripts/encode.py "$winner" .local/trial/{gear,bearing}/play.parquet --batch-tokens "$width"
python scripts/train_spark.py rl "$winner"
python scripts/diagnose_trial.py gpt-oss inkling
python scripts/cache_decoder.py --groups bearing --roles train --inspect
python scripts/cache_decoder.py --groups science extra gear bearing
python scripts/cache_decoder.py --groups drive
python scripts/train_decoder.py both
```

The boundary cache has a default free-space reserve of 900 decimal GB, adjustable via `--reserve-gb`. Cache construction is resumable by microbatch. Training restarts at the latest verified optimizer update. Tensor-only restart files alternate between two slots. The recipe includes source digests, the starting adapter and cache identities. Use a new output directory for changed experiments. The test cache requires a checkpoint lock.

The validation controls include a ranking by training-label frequency, a ranking by mean training utility when the action is legal, and exact uniform sampling without replacement. The context test takes the expectation over every permutation of predictions among briefs for the same geometry. The difference from correctly paired utility measures the benefit of matching a proposal to the requested conditions. Repeat with whole five-action lists to preserve their internal diversity. These diagnostics do not enter the model selection score.

## What learns

Start from the top supervised seed of the selected model. Keep its rank-64 output adapter. Add rank-32 updates to all four attention projections in the final four transformer layers. Store the frozen prefix at the input to the first adapted block, including Inkling's residual blocks when applicable. Preserve every prompt position. Recompute attention, routing and feed-forward transformations in those layers on every update. Check the replay against each original prompt's final state on the first, middle and last microbatches per file before optimization.

The four supervised passes use cross entropy over legal actions with a 15% contribution from the full vocabulary. The expected loss weights are 22% static gears, 25% moving gears, 20% bearings and 33% science. Use the best validation score, including the starting point, before the self-play stage.

During six league epochs, the policy samples 16 moves per brief. An independent opponent plays from the current policy half the time and from a uniformly selected frozen epoch otherwise. Both see the same problem and perturbations. The payoff is half the sign of the utility difference plus half the hyperbolic tangent of three times that difference. Return the opposite to the other player. Train on the current player's samples, using a leave-one-out baseline, a KL penalty to the supervised policy and an entropy bonus. Rehearse science at about one example per four game briefs. The 1,248,768 matchups in this stage reuse physical simulations, so a matchup count exceeds the number of independent trajectories.

Selection weights the geometry-averaged greedy utility at 25% for static gears, 25% for moving gears and 30% for bearings, with 20% for mean per-task science accuracy. Map utility from [−1, 1] to [0, 1] for this calculation. Include epoch zero so that a regression cannot win by default. Separate the best updated policy from the recommended checkpoint. Only evaluate held-out designs after selection.

### Does changing the labels help?

The [matched experiment](robust.md#what-changed-in-the-model) retains the original v1 checkpoints and uses the saved, unmodified GPT-OSS states. Fitting 15 new output adapters isolated a supervision change on the same 8,563 requests. On average it improved static gear placements but reduced moving gear passes. The overall advantage over nominal labels vanished after self-play. These additional fits and the [experimental export](../cards/placement-head.md) stay outside the seven v1 packages.

## Placement selection

On December 19, 2026 the full GPT-OSS-120B checkpoint ran with its native MXFP4 experts on the Spark. The placement adapter has 2,904,192 trainable parameters. [Supervision](../reports/placement/sft.json) took 1,895 updates and 8,154 seconds for 47,102,000 token positions. [Self-play](../reports/placement/rl.json) took another 814 updates and 4,413 seconds for 23,964,853 positions. The largest Torch allocation was 65.37 GB. Those times exclude the initial frozen-prefix cache and the earlier comparison.

| Validation checkpoint | Static gear | Moving gear | Bearing | Science | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched supervised projection | 0.4249 | 0.2435 | 0.6194 | 0.3689 | 0.426665 |
| [Supervision, epoch 3](../reports/placement/sft-curve.json) | 0.4023 | 0.2768 | 0.6361 | 0.5723 | 0.475063 |
| [Self-play, epoch 4](../reports/placement/rl-curve.json) | 0.4773 | 0.3182 | 0.5751 | 0.5494 | 0.481268 |

The [selection receipt](../reports/placement/locked.json) fixes both adapters and chooses the fourth self-play epoch. Against supervision, this raises the weighted validation score by 0.0062. Both gear scores improve. Bearings and science regress. Treat these numbers as checkpoint selection measurements. The next test uses separate parts and molecular compositions.

## Held-out placement results

We froze the validation choices before opening the [4,934-question test](../reports/placement.json). It includes 960 static gear requests, 960 drive requests, 512 bearing requests and 2,502 science questions. All 150 cached batches reproduced their reference states exactly. The three machine columns use the rescaled mean utility. Each row uses the same constrained decoder.

| Checkpoint | Static gear | Moving gear | Bearing | Science | Weighted score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original GPT-OSS-120B | **0.3856** | 0.2859 | 0.6418 | 0.3323 | 0.42687 |
| Projection, supervised | 0.3007 | 0.2962 | 0.6434 | 0.3729 | 0.41681 |
| Projection, self-play | 0.3077 | 0.2955 | **0.6591** | 0.4000 | 0.42853 |
| Attention, supervised | 0.3137 | 0.3004 | 0.6582 | **0.5670** | 0.46439 |
| Attention, self-play | 0.3501 | **0.3389** | 0.6503 | 0.5635 | **0.48007** |

For the selected model, the [gain over supervision](../reports/paired-test.json) was +0.01568. The 5th and 95th percentiles were +0.00446 and +0.02409 across 4,096 paired reweightings. The [gain over the original](../reports/paired-pretrained.json) was +0.05320, with percentiles +0.02598 and +0.08023. These are sensitivity checks over 1,745 groups with **one** continuation seed. The machine groups include only three gear pairs and eight shaft designs. Reweighting these examples cannot establish performance on arbitrary new geometries.

| Machine | Requests | With a feasible move | Original | Supervised | Self-play | Any of the first five from self-play |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moving gears | 960 | 241 | 42 | 86 | **175** | 203 |
| Static gears | 960 | 450 | **267** | 196 | 245 | 365 |
| Bearings | 512 | 512 | 501 | **504** | 491 | 512 |

All feasible drive moves belong to H16–S16. For S8–H16 and S16–S32, none of the 75 moves cleared every short-screen condition on any of 640 requests. On the 241 solvable requests the learned policy found a passing first move 72.6% of the time. A single fixed move learned from average training utility passed 161 requests. Ranking by training label frequency found at least one pass in 215 requests with five calls. Compare the [longer tests](motion.md#complete-cycles-on-held-out-meshes) before drawing conclusions about deployment.

On each geometry, randomly permuting the policy's proposals across requests lowers expected first-move utility by 0.0890 on static gears, 0.0392 on drives and 0.0079 on bearings. The original model chose the same first action for every request within each geometry. Its static performance is a useful warning about easy default choices. The final adapter assigned 99.98%, 99.86% and 99.82% of its unconstrained probability to legal machine moves, respectively.

The [science breakdown by task and source](data.md#what-did-gpt-oss-learn-from-the-science-questions) weights the eight tasks equally in its headline score. Accuracy ranges from 91/500 on signed force direction to 288/300 on population. See the [label correction](data.md#independent-alignment-with-the-authors-archive) and [local force experiment](#local-force-study).

```sh
python scripts/paired_scores.py self_play supervised --test runs/continuation/gpt-oss/test --report reports/paired-test.json
python scripts/paired_scores.py self_play pretrained --test runs/continuation/gpt-oss/test --report reports/paired-pretrained.json
python scripts/force_sensitivity.py
python scripts/evaluate_editor.py
```

## Retaining valid outputs

With three seeds, the GPT-OSS projection league raised mean validation score from 0.4570 to 0.4731. The [paired differences](../reports/paired-rl.json) were −0.0040, +0.0179 and +0.0345. The 5th to 95th percentiles from paired reweighting ran from −0.0079 to +0.0324. The [context controls](../reports/rl-controls.json) show little gain from matching a prompt to its individual proposal. This is weak evidence of a general improvement.

The best projection league seed under the constrained metric put a mean probability of only 0.00000149 on the set of legal gear answers in the full vocabulary. The RL loss had normalized over legal answers. It could improve their relative ranking while lowering them all compared with prose or science responses.

Ran a separate [three-seed CPU replay](../reports/format-probe.json) on the same saved GPT-OSS states. CPU and CUDA draw different competitors. Compare rows within the CPU replay. The additional term multiplies the negative log probability of the whole allowed set in the full vocabulary. It requires the list of valid codes, with no access to a winning move.

| Weight | Validation score | Legal gear mass | Legal bearing mass |
| ---: | ---: | ---: | ---: |
| 0 | 0.47486 | 0.1143 | 0.5403 |
| 0.02 | 0.47227 | 0.9781 | 0.9930 |
| 0.10 | 0.47451 | 0.9982 | 0.9995 |

Selected 0.10 for the attention league. This preserves the original data, opponent schedule, supervised loss and selection weights. The projection comparison and its self-play control remain unchanged. Rerun the probe with `OMP_NUM_THREADS=1 python scripts/format_probe.py --root runs/format-cpu`. To reproduce the original decoder plan, supply `--config configs/continuation.json` and a separate output directory to the decoder scripts.

## Try the placement model

**Can you beat 15 passes in 36 starts?** Put an eight-tooth gear on a parallel shaft beside a sixteen-tooth gear. Choose the spacing, axial offset and starting tooth offset. The same setting has to work under small placement errors, two loads and two speeds. These are warm, two-pitch tests from the S8–S16 training family. This example is for learning the tool.

The installed package includes the recorded GPT-OSS decision, Tom Moore’s two parts and 11,700 measurements in [a compact table](../examples/drive/placement.npz). Start with a fresh output directory. The first two commands run offline without Torch or a C compiler. Choose your own three digits before opening `menu.json` from the last command.

```sh
nanollm place first --no-xyz
nanollm place mine --opening 220 --no-xyz
nanollm place five --budget 5 --compare-all
```

Read the prompt in `first/design.json`. For [this request](../configs/beam.json), X increases spacing from 78.25 Å in 0.50 Å steps. Y increases axial offset from −4 Å in 2 Å steps. X and Y each range from 0 to 4. Z selects 0, 1 or 3 follower teeth with digits 0, 1 or 2. Keep leading zeros. `220` repeats the trial in the prompt. Replace it and choose a new folder to try again.

| Who chose | Code | Passes at the nominal setting | Passes across 36 settings | Rank by utility |
| --- | --- | --- | ---: | ---: |
| Trial shown to the model | 220 | No | 3 | 65 |
| GPT-OSS with the placement adapter | 302 | No | 15 | 28 |
| Best utility among its first five proposals | 301 | Yes | 16 | 4 |
| Best utility across all 75 choices | 440 | Yes | 18 | 1 |

Twenty-five placements pass at the nominal setting. **None passes all 36.** The model sees the trial, never the alternatives’ scores. `--compare-all` writes the complete menu after selecting a design. Utility gives the worst score half the weight, the nominal score a quarter and the mean score a quarter. Ranking by the number of passing cases can give a different answer.

- `design.json` records each attempt, the chosen placement, proposal probabilities when present and whether it passed every condition.
- `conditions.json` reports each launch, including collisions and missing readings. The 36 settings cross three spans, three axial offsets, two loads and two speeds. The command looks up earlier simulations and recomputes the score.
- With a C11 compiler and without `--no-xyz`, the command seats the chosen pair and writes `design.xyz` in Å when seating succeeds. The selected five-proposal drawing contains 15,824 atoms. A loaded, stationary pose does not guarantee motion.

### Make a fresh prediction

Use a free GPU and the [CUDA environment](#execution). The pinned GPT-OSS-120B base files occupy 65.28 GB on disk. In the checkout, download only those files if missing. Verify the adapter independently before inference. Set the offline flags **after** downloads. Make the include and Triton cache paths absolute as in the setup instructions.

```sh
export PYTHONPATH="$PWD/src"
python scripts/models.py gpt-oss --weights --max-gb 66 --reserve-gb 100
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
python -m nanollm.cli place live --adapter artifacts/snapshots/v1/nanollm --budget 5 --compare-all
```

The path above assumes the [original adapter](#v1-adapter-snapshots). For the tagged 1.0.0 copy, run `atompile release --get nanollm` before setting the offline flags, then substitute `artifacts/snapshots/1.0.0/nanollm` for the adapter path. Pass `--checkpoints PATH` if the parent of `gpt-oss/REVISION` is elsewhere. On a prepared CUDA host the live command needs the placement adapter and base model, with no separate AtomPile checkout. The worker loads a single local checkpoint and uses the same 75-action prompt as the recording.

From the checkout on a Linux CUDA machine, use `--stream-experts` to keep just one transformer layer's expert weights on the GPU at a time. This uses the same local 120B checkpoint, native packed weights and attention adapter. The attention layers and vocabulary weights stay on the GPU. Each prediction reads about **61 GB** of expert tensors from local files. This mode is for occasional inference and requires the [Spark dependencies](#execution), including the CUDA build of Torch, Triton and the Python development headers.

The following two commands assume you verified the tagged adapter and prepared the base checkpoint as above. Use fresh output directories. The second command changes the sign of the load, including the overload test.

```sh
adapter=artifacts/snapshots/1.0.0/nanollm
python -m nanollm.cli place forward --stream-experts --adapter "$adapter" --budget 5 --compare-all
python -m nanollm.cli place reverse --stream-experts --adapter "$adapter" --budget 5 --compare-all \
    --brief examples/briefs/drive-reverse.json
```

The [two live runs](../reports/placement-stream.json) used the [public placement adapter](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0). We downloaded all 24 files anonymously and verified them before each run. At +810 pN nm the fresh order was `302 202 301 220 201`. The [earlier recording](../examples/recordings/drive.json) gave the same order. All 180 condition records and the 15,824-atom coordinate file matched exactly. The five conditional probabilities differed by at most 8.46 × 10⁻⁹. The total probability assigned to the 75 legal actions differed by 1.30 × 10⁻⁶ or less. Live inference and replay use different precision when normalizing logits and storing probabilities.

At −810 pN nm the model proposed `202 302 220 212 200`. Its first choice passed 14 of 36 checks, down from 19 if we had simply reused `302` from the original list. With five tries the two lists tied. Evaluating either one at the new load selected `302`, which passed the most conditions and ranked third by utility. Code `400` ranked first by utility. Repeating the selected code manually gave the same coordinates and 36 results as the live run. [Check both examples on a CPU](../tests/test_stream_result.py).

These are two examples on the same S8–S16 training grid. The policy sees a reference trial, then proposes five mountings before any of their scores are revealed. The comparison ranks the selected mounting by the [utility used by the game](#try-the-placement-model). No mounting passed all 36 conditions for either direction. For a held-out result, see [the full placement test](#held-out-placement-results).

On the project DGX Spark, the two complete placement commands took 59.1 and 60.5 seconds respectively, after download and verification. Peak allocated CUDA memory reported by PyTorch through prediction was 9.57 GiB in both runs. The streaming worker limits its PyTorch allocator to the smaller of 16 GiB and 80% of device memory. These measurements exclude other CUDA allocations, filesystem caches and host memory. They do not establish a minimum GPU size or predict the runtime of a different disk.

For another task, copy the `brief` object from [beam.json](../configs/beam.json), change `goal` to `reaction` or `tracking`, and pass `--brief request.json` with `--adapter` or `--opening`. Keep S8–S16. The included table also covers signed loads ±360 and ±810 pN nm and both 18 and 54 ps per pitch. A changed request requires a new prediction or a manual move. Use [the full workspace](data.md#run-a-design-episode-from-a-snapshot) for other gear pairs.

To verify the offline measurements, run `python scripts/placement_table.py PATH_TO_MACHINES` in a checkout with nanoLLM installed. It checks the three source hashes, reads all trajectories and compares each entry in 19 arrays. Add `--write new.npz` to rebuild the extract. On the Spark, [the original command](#replay-the-proposals-on-a-cpu) and the compact five-proposal run produced byte-identical design reports and coordinates.

## Run one design on the Spark

On a prepared Spark, start in the checkout with a free GPU, the pinned GPT-OSS checkpoint under `.local/checkpoints`, the [GPU environment](#execution), the reference parts and the [motor adapter](#v1-adapter-snapshots). The 120B checkpoint uses much of the Spark’s unified memory. Run it separately from other large model servers. A [timed session](../reports/session.json) spent about six minutes loading the backbone. For a quick test, [replay the existing prediction on a CPU](library.md#watch-both-motors-on-the-same-clock).

```sh
. .models/bin/activate
export PYTHONPATH="$PWD/src"
export C_INCLUDE_PATH="$PWD/.local/python-dev/usr/include:$PWD/.local/python-dev/usr/include/python3.12:$PWD/.local/python-dev/usr/include/aarch64-linux-gnu"
export TRITON_CACHE_DIR="$PWD/.local/triton"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
python -m nanollm.cli compose examples/briefs/assembly.json artifacts/my-first-motor \
    --adapter artifacts/snapshots/v1/nanollm-motor --record-to artifacts/my-ranking
python -m nanollm.cli compose examples/briefs/assembly.json artifacts/my-four-motors \
    --recorded artifacts/my-ranking --budget 4
```

The first command after setup loads the model, saves the rankings and simulates its most likely design. The second uses the **same prediction** and screens four candidates on the CPU. Both export `pair.xyz` and `pair.mol`. Check `motor.json` for `admissible`, `failures` and `credit`. In the [worked example](library.md#watch-both-motors-on-the-same-clock), the first design falls below the required speed. The best of four passes with 91.1% of target work. The [larger comparison](library.md#two-cycles-on-each-installation) shows cases where screening hurts.

To design for a new brief, copy [assembly.json](../examples/briefs/assembly.json), change the signed load in pN nm or the time per tooth in ps, and use that path in both commands. Each changed brief needs a new ranking and fresh output directories. The motor policy chooses from 16 programs for each of S8–S8, S8–S16, S16–S16 and S16–S8. For many briefs or for different tasks, use [one model session](#change-tasks-without-reloading-gpt-oss).

## Using an adapter

Lock a checkpoint by validation before preparing the final test features. The test command checks the lock, replays the saved adapters and exports the selected one as SafeTensors and PEFT metadata. Keep the pinned base weights, tokenizer, table files and compiled contact kernel available locally.

```sh
python scripts/evaluate_decoder.py lock
python scripts/assess_science.py cache
python scripts/evaluate_decoder.py test
python scripts/assess_science.py score
python scripts/design.py drive configs/beam.json runs/example-drive --adapter artifacts/models/nanollm --editor runs/editor
python scripts/design.py gear examples/briefs/gear.json runs/example-gear --adapter artifacts/models/nanollm --budget 1
python scripts/design.py bearing examples/briefs/bearing.json runs/example-shaft --adapter artifacts/models/nanollm
```

The [design command](../scripts/design.py) opens an unused output directory, saves a JSON record of every simulator call, and exports Ångström coordinates for a seated result when possible. With a budget of one it evaluates the leading program. With five it tests five distinct language model proposals and returns the highest measured utility. Adding the editor gives it four attempts to revise the language model opening using feedback. For a manual control use `--opening 220 --budget 1` on a gear brief in place of the adapter. A failed design is reported even if it was the best of the attempts.

The [paired sensitivity analysis](../scripts/paired_scores.py) compares predictions on the identical observations. Draw one exponential weight per distinct composition or whole machine and reuse it across related tasks. Draw optimizer seeds in pairs with replacement. Keep the task weights fixed and report the 5th, 50th and 95th percentiles over 4,096 draws along with the effect of dropping each machine. Small numbers of geometries and selection on validation limit interpretation. This is a sensitivity check, not evidence of calibrated coverage.

## Change tasks without reloading GPT-OSS

Use a single [DesignSession](../src/nanollm/session.py) for repeated queries and designs on the GPU host. Each role has its own trained policy. The same transformer can serve all of them in sequence. The first call opens the model and placement adapter. Later calls keep the frozen layers and replace all attention and output factors together. A retained handle always selects its own factors again before a prediction.

Run from the checkout in the [GPU environment](#execution) with the pinned backbone. Pass the directory containing `nanollm`, `nanollm-assembly`, `nanollm-force`, `nanollm-revision`, `nanollm-library`, `nanollm-motor` and `nanollm-commission`. For the release use `artifacts/snapshots/v1`. On the training host pass `DesignSession("artifacts/models", motor_path="artifacts/alternatives/nanollm-motor")`. Load the original geometry and simulator tables for design requests. An isolated XYZ query alone requires no machine tables. Each output path must be new.

```python
import json
from pathlib import Path
from nanollm.session import DesignSession

gear = json.loads(Path("examples/briefs/assembly.json").read_text())
beam = json.loads(Path("configs/beam.json").read_text())
frame = Path("examples/contacts/h15558-2-damped.xyz")
with DesignSession("artifacts/snapshots/v1") as designer:
    print(designer.query(frame, 28, "angle")["answer"])
    print(designer.direction(frame, 28)["unit_vector"])
    state, predictions = designer.place("drive", beam, budget=5, revise=True)
    print(state.best[0], state.best[1].admissible)
    designer.assemble(gear, "artifacts/my-gear", adjust_edit_prior=True,
                      record_to="artifacts/my-prediction.json")
    designer.assemble(gear, "artifacts/my-shortlist", library=True, budget=4,
                      record_to="artifacts/my-shortlist-recording")
    powered = designer.assemble(gear, "artifacts/my-motor", motor=True,
                                record_to="artifacts/my-motor-recording")
    print(powered["motor"]["admissible"], powered["motor"]["failures"])
    sample = json.loads(Path("artifacts/snapshots/v1/nanollm-commission/example.json").read_text())
    print(designer["commission"].predict(sample["prompt"], sample["menus"][0]))
```

Indices start at zero. The direction is a unit vector in the file's coordinates. Its sign is a model prediction. It has no force magnitude. The assembly calls save a complete machine, including coordinates, bonds and the simulation result. Use `nanollm challenge artifacts/my-gear` to stress the first design. Compare multiple predictions on the same request through the [replay commands](#replay-the-proposals-on-a-cpu).

Access the conditional policy directly with `designer["placement"].predict(prompt, actions, keep=5)`. Use exact AtomPile prompts and legal menus. Other handles are `assembly`, `force`, `revision`, `library`, `motor` and `commission`. For new measurements on the large motor, use [the adjustment command](commission.md#export-the-atoms-and-bonds). Use the single-threaded session from its opening thread. It reads additional adapters as needed, checks the model revision, tokenizer, parent checkpoint, every factor shape and metadata hashes before switching. It never adds one task's update on top of another.

The [switch test](../scripts/check_session.py) checks each task against a saved single-adapter run. On returning to an earlier task it compares every logit, including those outside the legal menu. The optional example directory also exercises site questions, a placement, a feedback episode, the three assembly policies and a commissioning decision. For the two program policies, the comparison checks the probabilities of the 16 complete programs as well as the individual field rankings.

```sh
python scripts/check_session.py artifacts/snapshots/v1 \
    --examples artifacts/mixed-session --report artifacts/session-check.json
```

On the Spark the [seven-policy run](../reports/session.json) took 512.2 seconds, including 377.8 seconds to load the backbone and first adapter. All 15 comparisons matched the separately loaded **native** readers exactly on the recorded probabilities. Revisiting a policy gave zero change across all 201,088 logits. The final placement call also reproduced the opening logits after the intervening feedback, geometry and commissioning examples. This checks one prompt per policy. The [independent PEFT loads](#v1-adapter-snapshots) can differ slightly because of output precision.

The revision example opened with `302`, tried `421`, `441`, `432` and `321`, then retained `441`. The adjusted assembly reproduced the published example's XYZ and MOL. On that same request the two program adapters chose the same geometry as each other. The [motor trial](library.md#watch-both-motors-on-the-same-clock) failed the speed test. The [large-drive adjustment](commission.md#export-the-atoms-and-bonds) chose `021` for the first commissioning case. The [offline tests](../tests/test_session.py) verify the session order, check the hashes and decisions against all seven independent records and recover the installation change.

## Does the model read the coordinates?

[Transform the held-out questions](../scripts/assess_science.py) after locking the policy. The cache command includes all primary tests. For the primary tests alone use `python scripts/cache_decoder.py --roles test`. No transformation contributes to checkpoint selection.

- Rotate every displacement by cycling x, y and z. Force labels must rotate with them. Counts, angles and atom identities stay unchanged.
- Change the input order. Preserve the angle query's first two neighbors as a pair.
- Move every answer to another letter. Following the same meaning now requires a different letter.
- When possible, change the shell cutoff or which neighbors define the angle so that the printed numbers require a different answer. Recompute the target using only the visible coordinates. Skip new thresholds near a rounding boundary.

Each intervention starts with the same original question. Discard collisions with training, validation and test prompts, and duplicates among generated questions. Report the fraction correct on both versions alongside consistency under the known label permutation. A policy can be consistent and consistently wrong. For target changes, report how often the response changes and how often both answers are right. A change alone is insufficient. Local force and species prediction remain underdetermined because the prompt truncates the environment. Compare the base, supervised and self-play checkpoints on the same variants. Batch-dependent arithmetic can also affect predictions.

### Paired coordinate results

The [5,471 interventions](../reports/coordinate-tests.json) start from 1,640 held-out site prompts. The table reports the percentage correct on **both** the original and its variant after self-play. Each comparison keeps the geometry and answer fixed up to the specified transformation. The menu move requires choosing a different answer letter.

| Task | Pairs per transformation | Axes cycled | Neighbors reordered | Menu relabeled |
| --- | ---: | ---: | ---: | ---: |
| Species | 500 | 73.6% | 63.2% | 67.8% |
| Angle | 320 | 20.3% | 21.3% | 5.0% |
| Shell | 320 | 32.2% | 31.6% | 4.7% |
| Force | 500 | 2.8% | 6.4% | 1.8% |

The model can usually identify the hidden element across transformations. Its original species accuracy was 76.4%. The angle and shell answers often depend on the letter assigned to a value. On the changed-target variants it got both answers right on 15/318 angle pairs and 36/233 shell pairs. On force, 15.6% of responses transformed consistently with an axis cycle, close to the 16.7% expected from independent uniform choices. The trained placement checkpoint is unreliable as a force predictor. This diagnostic uses the original frozen labels for comparability.

## Check an interrupted training run

The resumable state saves the unscaled training tensors and their Adam moments in alternating slots. The epoch files use inference weights. In particular, the saved output A factor incorporates the feature normalization scale. Loading an inference file and dividing that factor by the scale can introduce a final-bit difference. To continue an interrupted stage, use the same training command with its original run directory. Its recipe and slot digests protect the continuation.

The optional [CPU check](../scripts/check_restarts.py) reads the underlying Safetensors directly with NumPy. For each completed stage it verifies every epoch and opponent hash, checks the optimizer step counts and the shape and finiteness of the moments, reconstructs the deployed factors of the last epoch and compares the bytes. An earlier epoch can still win validation. This check uses the private training files, including optimizer state.

```sh
python scripts/check_restarts.py --report artifacts/state-check.json
cmp artifacts/state-check.json reports/restarts.json
```

The [record](../reports/restarts.json) matched byte for byte on the Spark and Mac. Across 12 stages the CPU reader reproduced all 408 final factors exactly, checked 1,224 optimizer tensors and verified 34 saved opponents. In every case, the first league weights matched the selected supervised weights. That check matters when a model peaked before the last epoch. For example, the library model started self-play from **epoch 1 of 4**.

| Policy | Supervised updates | Supervised epoch used to start play | League updates | Best league epoch including the start |
| --- | ---: | ---: | ---: | ---: |
| Placement | 1,895 | 3 | 814 | 4 |
| Assembly | 336 | 5 | 96 | 0 |
| Force | 658 | 3 | 165 | 0 |
| Revision | 783 | 4 | 389 | 4 |
| Library | 224 | 1 | 104 | 7 |
| Motor | 224 | 4 | 104 | 5 |

Epoch 0 means the supervised policy retained the best validation result. These six policies preserve optimizer state. [Commissioning](commission.md#reproduce-the-study) saves inference weights at each epoch and has its own checks for the fitting history, duels and sealed choices. It has no mid-epoch optimizer restart. The small restart regression also compares interrupted and uninterrupted runs. Both hosts produced bitwise equal final weights.

## V1 adapter snapshots

The [public repository](https://huggingface.co/nicktitterton/nanollm) has seven branches. See the [download guide](../RELEASE.md#recover-the-exact-v1-files) for immutable revisions and the license for the new weights.

Once each held-out evaluation and adapter export is complete, compare the project's exact readout with a standard PEFT forward pass. Run `check_adapter.py` in the GPU environment with PEFT 0.22.0 importable. For a separate PEFT installation on the Spark, use `export PYTHONPATH="$PWD/.local/peft:$PYTHONPATH"` in the shell that runs these checks. It loads a single pinned MXFP4 model, scores the furnished example with PEFT, unloads the low-rank layers without merging and attaches the project reader to the same underlying weights. The readout checks the last hidden vector, action distribution and maximum logit change, including the change after rounding to the standard output dtype.

```sh
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 OMP_NUM_THREADS=1
python scripts/check_adapter.py placement
python scripts/check_adapter.py assembly
python scripts/check_adapter.py force
python scripts/check_adapter.py revision
python scripts/check_adapter.py library
python scripts/check_adapter.py library --adapter artifacts/alternatives/nanollm-motor --report reports/reader-motor.json
python scripts/check_adapter_commission.py
```

The snapshot builder can run on a CPU with the optional `train` and `hub` dependencies. It needs the relevant receipt trees, exported adapters, training and test results, model metadata, tokenizer, CAD and simulator tables. The base weight shards are unnecessary for this step.

```sh
python scripts/package_model.py placement --trial runs/trial --forward reports/reader-placement.json
python scripts/package_model.py assembly --forward reports/reader-assembly.json
python scripts/package_model.py force --forward reports/reader-force.json
python scripts/package_model.py revision --forward reports/reader-revision.json
python scripts/package_model.py library --forward reports/reader-library.json
python scripts/package_model.py motor --forward reports/reader-motor.json
python scripts/package_commission.py
for policy in placement assembly force revision library motor
do
  python scripts/package_model.py "$policy" --check-only || exit 1
done
```

Each folder under `artifacts/snapshots/v1/` includes an example, model card, unmodified adapter files, the selected test report, training curves, upstream notices and hashes. The audit compares every exported tensor with the selected sparse checkpoint. Non-action rows of the output update must be exactly zero. Each card includes both supervised and self-play measurements even if the chosen checkpoint predates the league. The builder opens both the Hub card and PEFT configuration locally. The builder runs offline. New v1 adapters are released under Apache 2.0. The base checkpoint and third-party sources retain their own terms.

The [placement export](../reports/reader-placement.json) was checked on the complete model with PEFT 0.22.0. On the 270-token mounted-gear request the final hidden vectors matched exactly. Both readouts gave the same first five proposals in order. PEFT's BF16 output assigned the best move a conditional probability of 0.1674 versus 0.1753 for the project reader. Total variation over legal moves was 0.01298. This single prompt checks interoperability. Other requests can have closer ties.

The [assembly export](../reports/reader-assembly.json) also passed the direct PEFT 0.22.0 comparison. The final hidden state matched exactly on the 262-token brief. All five argmax choices agreed and total variation ranged from 0.00594 to 0.00985 by field. Probabilities are conditional on the allowed codes. Independent unrestricted generation can produce an invalid response.

### Match model snapshots to AtomPile

Stage AtomPile and the model snapshots under the same directory and then run the [combined check](../scripts/check_bundle.py). It verifies the checksums, opens each dataset configuration and split offline and loads each PEFT configuration. When the local force snapshot is present it also checks the training sites, the paired Cartesian and local test prompts, the parent checkpoint and both gear contact panels. It matches cache input hashes and row counts against the archived prompts for each stage. It checks that the original comparison used the same training and validation files for both models, that joint design started from the selected placement epoch and that the number of league contests matches the recorded physical evaluations. Include `--recordings` to check the example predictions against the released adapter hashes.

```sh
python scripts/check_bundle.py artifacts/snapshots/v1 --recordings examples/recordings --report reports/v1.json
```

The [v1 report](../reports/v1.json) lists prompt tokens **once per input partition**. The `optimization` section sums supervised and self-play token exposures, optimizer updates and duels once per adapter run. A repeated prompt contributes tokens on every optimizer pass. All epochs count, including ones after the best validation epoch. The initial projection comparison, prefix construction and evaluation are separate. These counts describe model training. The bytes and record counts in AtomPile describe the wider collection.

## Replay the proposals on a CPU

An adapter needs its original language model to score a new prompt. For the demonstrations you can record the legal alternatives once per prompt. The recording contains the actual request, rounded reference observation in the prompt, legal menus, conditional log probabilities, unrestricted mass and adapter hashes. It leaves out the outcomes of the proposed designs.

On a GPU host run each of these once with the corresponding exported adapter installed.

```sh
python scripts/record_policy.py placement
python scripts/record_policy.py assembly
```

The first command records the stock drive, static gear and sleeve requests. The second records the two-rotor request. Use `--dest` to keep separate predictions from different checkpoints. An assembly run can score multiple JSON briefs with `--requests`. This loads the backbone only once.

Replay on a CPU with the native kernels built. For joint design only `nanollm build reference` is needed. For placement use a [restored machine workspace](data.md#run-a-design-episode-from-a-snapshot) or rebuild its measurements.

```sh
nanollm synthesize examples/briefs/assembly.json artifacts/replay-one --recorded examples/recordings/assembly.json
nanollm synthesize examples/briefs/assembly.json artifacts/replay-eight --recorded examples/recordings/assembly.json --budget 8
nanollm design drive configs/beam.json artifacts/replay-drive --recorded examples/recordings/drive.json --budget 5
nanollm design gear examples/briefs/gear.json artifacts/replay-gear --recorded examples/recordings/gear.json
nanollm design bearing examples/briefs/bearing.json artifacts/replay-bearing --recorded examples/recordings/bearing.json
```

Each replay reconstructs the observation, checks the prompt and all actions, then runs the requested physical evaluation. The same observation can support a change of search budget, with no additional model calls. Attempts to reuse the file for a changed load, gear or measurement fail. The embedded digest checks file integrity. It cannot authenticate the recorded inference by itself. The [adapter reader check](#v1-adapter-snapshots) runs the underlying model independently.

### Check the release in a clean directory

For the tagged package, use [`nanollm replay`](release-1.0.md#replay-the-seven-adapters) on a CPU with a C11 compiler. It runs from the installed wheel. The Spark reproduced [all 13 decisions](../reports/release-replay.json) after an anonymous download. The following steps use the original research files and a source checkout.

After staging the seven adapters, AtomPile and the recordings, run the [replay script](../scripts/replay_examples.py) from the installed environment. It opens each requested adapter's files locally, checks their hashes and restores the required measurements from the snapshot in a temporary directory. The replay uses the installed package in isolated Python subprocesses with offline settings. It needs the compiled contact kernels, the small adapters and their recorded predictions. The full language model is only required to make new predictions.

```sh
python scripts/replay_examples.py artifacts/check --receipt reports/v1.json
```

Use an unused output folder. Its `replay.json` gives the source, hashes, decisions and eligibility checks next to the exported coordinates. The three placement examples get five proposals each. Joint assembly uses one and eight calls, plus the frequency-corrected choice. The two whole-program policies each use one and four proposals. The replay checks the steady motor again from the exported coordinates. Commissioning remeasures eight pitch periods, applies the saved adjustment and integrates a further 14.4 ns from a fresh start. Revision uses the parent model's opening and four new readings. The contact example checks 128 answers and 1,536 local energy measurements against the snapshots before moving one hydrogen. Passing the replay means that the recorded decisions and simulator inputs agreed with the checked files. A design may still fail its mechanical test.

For individual experiments, pass `--studies placement`, `--studies assembly`, `--studies revision`, `--studies force`, `--studies library`, `--studies motor` or `--studies commission`. Override the model parent directory and the dataset root with `--models` and `--dataset`. Without `--receipt`, `--index` or `--release` the script still checks the supplied files but does not pin a particular release.

### Replay without Torch or the full dataset

Start from a checkout with the [trusted snapshot index](data.md#verify-a-single-copy). Copy `machines` and the selected adapter directories under `artifacts/snapshots/v1`. The following uses a separate environment and requires a C compiler. Preserve the original recordings under `examples`.

```sh
UV_PROJECT_ENVIRONMENT=.local/portable-physics uv sync --frozen --no-dev
sh scripts/build-contacts.sh
.local/portable-physics/bin/python -I scripts/replay_examples.py artifacts/portable \
    --dataset artifacts/snapshots/v1/machines --index reports/snapshots.json \
    --studies placement assembly revision force
```

These four studies use `nanollm`, `nanollm-assembly`, `nanollm-revision` and `nanollm-force`. Revision also checks the placement model that supplies its opening action. The script hashes every file against the index, checks which AtomPile parent the Machines copy came from and binds model identities to the recorded calls. Use `--index` with an independently obtained trusted index. It lets the reader rely on the producer’s model audit. The full `--receipt` procedure above also inspects the exported tensors locally.

The CPU repeats the physical measurements where required and checks the resulting decisions. The predicted distributions in these examples belong to the original prompts. Running a different brief through the model requires the [GPU environment](#execution).

Omit `--studies` with all seven adapters present to replay all 13 examples. On the Mac the 758 MB Machines edition and the 42.85 GB parent produced identical decisions and 65 byte-identical output files. Only the top-level `replay.json` differed. It records the dataset identity and whether the independent release index was used.

## Local force study

The third attention pass scored 16.3% on 300 six-way force validation questions, close to the 16.7% uniform expectation. This motivated a separate study. Preserve the original model, split and score. Train a second continuation of the selected placement weights on a [fixed protocol](../configs/direction.json) that asks for directions relative to the surrounding atoms. The new experiment changes the frame, the prompt and training mixture. Only its own supervised versus RL comparison holds all three constant.

Each question uses a central atom and at most eight neighbors within 5 Å. Construct x along the nearest offset. For the y direction use the component perpendicular to x of the next offset whose sine with x exceeds 0.15. Complete a right-handed basis with x cross y. Break equal-radius ties using ordered lists of distances to the other neighbors. Discard unresolved ties. Sort tied displayed sites in local coordinates. Round the projected XYZ components and lengths to thousandths of an Å. The policy sees the printed geometry, element types and electronic method. The local basis and target use the original precision. The procedure is invariant to translations, atom order and proper rotations apart from numerical and rounding boundaries. Moving through a nearly tied distance can still change the anchors abruptly.

Start from Cartesian force questions so that we can compare both presentations on exactly the same sites. The parent filter requires a force magnitude between 0.05 and 30 eV/Å and a dominant component in the parent coordinate system. This screening can favor that frame. Exclude every original source row referenced by the primary experiment's frozen science files, then exclude the [suspect ANI-2x forces](data.md#verify-force-labels-before-fitting). This latter rule removed another 37,008 training and 3,076 validation candidates before balancing. The parent placement model had already seen 596 ANI-2x force questions. Preserve the reduced-composition split. Alternate C/H centers and other elements while rotating through available sources, with hash ordering within each stratum. Remove repeated prompts and repeated source rows in the oversample. The play split shares training compositions and has separate frames.

| Role | Sites | Sources | Reduced compositions |
| --- | ---: | ---: | ---: |
| Supervised | 16,384 | 42 | 9,749 |
| League play | 4,096 | 41 | 2,622 |
| Validation | 1,536 | 34 | 1,083 |

Define alignment as the dot product between the chosen unit vector and the normalized reference force. One is ideal, negative values point uphill to first order. The best discrete choice is generally below one. The supervised answer maximizes alignment. In play, sample 16 duels per site against the current policy or a previous snapshot, scoring differences in alignment with the design league's payoff function. Retain a KL penalty, entropy bonus, legal-token penalty and supervised rehearsal. Select on mean top-choice alignment on validation, allowing an unchanged starting checkpoint and requiring an actual RL update for the self-play comparison. Estimate paired differences by resampling reduced compositions 4,096 times and taking the 2.5th and 97.5th percentiles. The [finite energy diagnostic](contacts.md#does-a-small-move-lower-the-energy) is separate.

The [validation controls](../reports/direction-baselines.json) show why six-way accuracy alone is inadequate. Always choosing −x got 615/1,536 right with alignment 0.206. A radial regression got only 597 right but improved alignment to 0.286. The linear estimator predicts a vector by summing neighbor directions weighted by piecewise linear functions of distance at 0.05 Å spacing. Fit a common curve plus corrections for the 64 most frequent ordered element pairs by least squares with unit ridge penalty. Its inputs come from the same printed prompt. A perfect menu selector would have alignment 0.869.

Generate the tables once. Use the Spark model environment for the `force_model.py` commands. Require the primary selection and [step questions](contacts.md#does-a-small-move-lower-the-energy) before fitting, and the local validation selection before constructing test questions.

```sh
python scripts/local_questions.py make
python scripts/force_report.py --validation
python scripts/force_model.py cache
python scripts/force_model.py fit
python scripts/local_questions.py make --test --report reports/force-questions.json
python scripts/force_model.py cache-test
python scripts/force_model.py test
python scripts/force_report.py
python scripts/force_examples.py
```

### Did learning the local axes help?

On the [2,048 reserved sites](../reports/force-questions.json), the local policy improved markedly over its parent. A simple fitted model of radial forces did at least as well on mean alignment. The [full comparison](../reports/direction.json) covers 31 sources and 1,470 reduced compositions. Each method picks one of the same six unit vectors. Positive projection means that moving an infinitesimal distance along the chosen vector would lower the reference energy.

| Local rule | Best direction / 2,048 | Mean alignment | Positive projection |
| --- | ---: | ---: | ---: |
| GPT-OSS before adaptation | 432 | −0.155 | 40.3% |
| Placement adapter | 578 | 0.090 | 54.8% |
| Away from nearest site | 778 | 0.182 | 61.8% |
| Supervised, selected | 844 | 0.257 | 66.0% |
| Self-play | 875 | 0.277 | 67.0% |
| Radial regression | 823 | 0.286 | 68.7% |
| Best available choice | 2,048 | 0.869 | 100% |

The Spark processed 16,015,092 prompt tokens over four supervised epochs and 5,010,624 over four league epochs with 262,144 duels. Validation selected supervised epoch 3 at 0.2792, just ahead of league epoch 2 at 0.2782. We kept that selection after the test. Mean alignment improved over the placement adapter by 0.167 with a paired 95% interval of 0.123 to 0.206. The league's 0.020 advantage over supervision was uncertain (−0.005 to 0.045). So was the selected model's −0.030 difference from the radial fit (−0.068 to 0.016).

Even without new training the placement adapter improved from 0.014 to 0.090 when switching from file coordinates to the local axes. This changes both the question and the available choices. The [actual changes in energy](contacts.md#does-a-small-move-lower-the-energy) on the bushing are a harder transfer test. Moving just one hydrogen can make the interface worse even with a direction that points downhill.

For a new local query use `nanollm step`. On the [published check prompt](../reports/reader-force.json), the PEFT and training readers both chose A. Their probability vectors differed by 0.0158 in total variation. All 2,904,192 fitted parameters matched their normalized inference tensors in the separate [restart audit](#check-an-interrupted-training-run).

## Transfer to two moving carbon systems

The earlier force test withheld compositions. This [separate protocol](../configs/md22-motion.json) asks how the frozen local-axis model performs on the MD22 double-walled nanotube and buckyball catcher. Both were set aside for independent checks. We have already examined the nanotube trajectory with classical and learned potentials. Neither trajectory was used to fit the force adapter. A chemical composition can appear in other sources. These two systems do not measure transfer across all nanomachines.

1. Recover trajectory order using the frame numbers in the original source names. Measure energy changes between neighboring records and compare them with the negative force work estimated by the mean of the endpoint forces. Repeat in storage order to expose what a loader can lose by ignoring the frame numbers. Report absolute and root mean square errors and agreement on the sign when the energy change has magnitude at least 0.05 eV. This is a check on the recorded labels and order. Finite steps and printed coordinates limit the approximation.
2. Divide each ordered trajectory into 16 contiguous blocks of nearly equal size. Draw eight distinct frames per block and, per frame, two distinct carbon sites and two distinct hydrogen sites. Use the registered seed and draw without reading forces. Retain small and ambiguous forces. No substitutions are allowed. This gives each element equal weight, independent of its population.
3. Reuse the existing eight-neighbor question, six local directions and selected placement and force adapters. Apply the radial regression trained on the original 16,384 supervision examples as a control. Include the fixed rule that points away from the nearest site. The primary comparison is the change in mean alignment after force training. Compare the top action against the reference force direction and count exact six-way choices and positive projections separately.
4. Resample whole blocks with replacement within each trajectory. Report paired 5th and 95th percentiles over 4,096 draws. These intervals describe variation over the two measured motions. The trajectories are correlated and the block boundaries do not guarantee independence. This test cannot rank entire structures or predict the joint motion of two tubes from a few single-site predictions.

Freeze all four policies. Results from these measurements cannot change the checkpoints or the earlier held-out tests.

### Check the recorded work

The reserved source rows are out of time order. Sorting by the numerical suffix on the original configuration name restores frames 0 through 6,101 for the buckyball catcher and 0 through 5,031 for the nanotube. The source and normalized versions agreed on every site, position, force and energy at the stored precision. The labels use DFT-PBE+MBE.

| System | Consecutive indices | Mean absolute error in trajectory order | Mean absolute error in file order | Correct sign in trajectory order |
| --- | ---: | ---: | ---: | ---: |
| Buckyball catcher | 6,101 | 0.00289 eV | 3.831 eV | 4,732 / 4,732 |
| Double-walled tube | 5,031 | 0.00578 eV | 1.790 eV | 4,098 / 4,098 |

For each pair, subtract the earlier total energy from the later one. Approximate that change by taking the negative dot product of the average reference force on each site and its displacement, then summing over the sites. The measured energy change must have magnitude at least 0.05 eV to enter the sign column. Every transition contributes to the error. File order uses the same rows with different neighbors. The median root mean squared displacement per atom was 0.0166 Å for the catcher and 0.0126 Å for the tube in trajectory order, versus 2.427 Å and 0.691 Å in file order. This result uses the reference forces at **both** ends of each interval.

### Did the force adapter transfer?

[Mean alignment](../reports/md22-motion.json) improved by **0.2346** [0.2025, 0.2654] over the placement adapter. The radial regression remained stronger on both systems and on both elements. The force model trailed it by 0.3664 [0.3287, 0.4023] in alignment. Brackets give the paired block-resampling interval.

| Choice of local direction | Exact choice / 1,024 | Positive projection / 1,024 | Mean alignment | Catcher | Tube |
| --- | ---: | ---: | ---: | ---: | ---: |
| Placement adapter | 286 | 522 | 0.0109 | −0.0220 | 0.0439 |
| Away from closest site | 330 | 587 | 0.0935 | 0.0497 | 0.1372 |
| Force adapter | 409 | 680 | 0.2455 | 0.2479 | 0.2432 |
| Radial regression | 628 | 916 | 0.6119 | 0.5950 | 0.6288 |

Only a positive projection suggests a downhill infinitesimal displacement. One can choose a direction with a positive projection and still miss the closest of six axes. The largest gap for this control was on hydrogen. Its mean alignment was 0.7166 against the force adapter's 0.1628. On carbon the means were 0.5071 and 0.3282. Each group contains 512 sites. The radial model uses element pairs, distances and directions derived from the same rounded coordinates as the language model.

The [exported tables](data.md#recover-the-order-of-a-reserved-trajectory) include the local basis, the force in the original coordinates and the six projections. Reconstructing all 6,144 dot products independently changed none of the target labels or policy counts. The maximum absolute discrepancy was 2.23 × 10⁻¹⁶ or less.

A subsequent [fit on all training hydrogen vectors](hydrogen.md#how-much-can-eight-neighbors-tell-us) used the same eight printed offsets on the 512 hydrogen questions. The angular model chose the best axis 437 times, compared with 214 for the force adapter. Its training target is the force vector. It can also [compare two finite steps](hydrogen.md#try-a-site) for one hydrogen.

### Reproduce the trajectory test

Use the source objects and the normalized frames for `md22-cage` and `md22-tube`, the same local-axis training questions as before and the frozen adapters. The first command recovers the frame order and issues a blind list of questions. The radial baseline uses no adapter. Only the third command needs the language-model GPU environment.

```sh
python scripts/md22_motion.py prepare
python scripts/md22_motion.py radial
python scripts/md22_motion.py predict
python scripts/md22_motion.py report
python scripts/md22_motion.py verify
```

The source order check requires the pinned raw files. To work directly with the [snapshot](data.md#recover-the-order-of-a-reserved-trajectory), use the joined frame indices and the question table instead. The 1,024 prompts contain no force measurement, frame number or adjacent position. Their hashes did not occur among the 16,384 local-force training prompts.
