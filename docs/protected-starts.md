# Can we improve one start without breaking another?

On a [previous set of 512 gears](neighbor-repairs.md#what-did-a-net-gain-hide), self-play proposed 423 changes that improved the total. Of those, 397 broke at least one previously working start. Suppose that getting the old machine to work from a particular starting position took a lot of effort. Its owner might care much more about preserving that ability than about the average.

## Make one promise

**A repair wins if it recovers a failed start and preserves every working start.** Each drawing gets a single proposed change to one of its 16 follower teeth. No material is added. Keep a bit for each of the 128 starts, across 16 positions, both directions, two initial speeds and two motors. Compare the same start before and after. A net gain of five from six new passes and one loss counts as a failure.

The [protocol](../configs/protected-starts.json) fixes 2,048 new drawings for the S8 driver and H16 follower, a brake rated at 925 pN nm and all 48 substitutions on each drawing. The primary outcome is the fraction of the 2,048 drafts with a win at 20 fs. The primary comparison is the protected GPT-OSS-120B self-play ensemble minus the estimate it starts from. Use a 95% paired interval over 10,000 resamples of whole drafts. The same draft always contributes all its methods and all its launches.

## Learn from the direction of a change

A given edit changes one position from cut A to cut B. Gather measured training edits at that position, including B to A cases read in reverse. For each of the 128 starts separately, count how often a pass became a failure and how often a failure became a pass. Divide each by the appropriate number of initial passes or failures, adding three unchanged examples to each denominator. These are conditional estimates. A working start is at risk and a failed one has room for improvement.

For the working starts on a new request, multiply their estimated survival probabilities. For the failed starts, multiply their probabilities of staying failed and subtract from one. Multiply the two results. This approximation ignores correlations. It ranks candidate repairs and does not establish the probability that a manufactured gear works.

Use the log of the result, with a floor of 0.001 for each survival factor and for the chance of recovering at least one start. Add 0.15 times the signed gain from the [nearby-pair fit](neighbor-repairs.md#how-to-predict-a-repair). Round to multiples of 10⁻⁸. Call this combined estimate the prior. Keep the transition rule alone, two tables and the nearby-pair estimate as controls. A further control penalizes every start likely to change, regardless of whether it currently passes. It subtracts 1.5 times the average count of changed starts for the unordered substitution from the nearby-pair estimate.

The original 512 training groups serve both development and fitting. We explored mean turnover, transition tables, sparse regression on neighboring positions, penalties on estimated losses and the smoothing and geometry weights using eight folds of whole drafts. Report those values as development results. All choices for the next panel are fixed before the panel is drawn. The original 128 and 512 evaluation panels and the [three-attempt study](three-repairs.md) provide no training labels.

## What could we recover in training?

Only 591 of the 24,576 training changes kept every working start while gaining another. The exhaustive search found at least one such edit for 267 of 512 drafts. Keeping the biggest protected improvement on each would recover 1,134 starts. Another 1,473 edits gained more than they lost but broke one start each.

| Eight-fold development rule | Gears repaired without a loss | Starts recovered on those gears | All proposals with a net gain | Starts lost across all proposals |
| --- | --- | --- | --- | --- |
| Positive gain table | 23 | 117 | 351 | 1,863 |
| Nearby pairs | 36 | **198** | **403** | 1,622 |
| Nearby pairs with turnover cost | 54 | 116 | 231 | 1,279 |
| Frequency of strict success | 53 | 144 | 243 | 1,292 |
| Conditional transitions | 52 | 127 | 245 | 1,285 |
| Conditional transitions and nearby pairs | **59** | 154 | 261 | **1,260** |

The combined rule helped more gears without regressions, but the nearby-pair rule recovered more starts on its fewer successes. A failed proposal gets no credit even if one could roll it back. These [development scores](../reports/protected-training.json) guided the experiment. The independent panel will test the rule on new gears.

To reproduce the [labels, grouped estimates and payoff tensor](../reports/protected-training.json.gz), run `python scripts/workshop/protected_starts.py verify` from the repository root. Use `record` with empty output paths to generate them.

## Give self-play a different incentive

The designers see exactly the same cached GPT-OSS-120B prompts about failed starts during training. The original questions ask for higher total passes. We convey the extra constraint through the supervision and the game. For each training draft fit both components of its prior without that draft’s fold. Fit to all 512 groups for new predictions.

1. Train a rank-16 adapter on the final attention block for four epochs. Give a winning edit six points, an edit with one loss and a net gain two points, and other edits zero. Fit to the softmax across the 48 scores.
2. From the same supervised weights, train two separate six-epoch continuations. One tester is uniform. The other learns simultaneously. The designer receives one point for a win and loses half a point if it breaks any working start in the condition challenged by the tester. A tester chooses one of eight conditions, each covering all 16 positions.
3. As in [Three Repairs](three-repairs.md#change-how-the-correction-is-trained), center the changes in the 48 legal logits before applying the hyperbolic tangent, add the bounded corrections to twice the prior, then average log probabilities across three seeds. The older centered self-play ensemble keeps its original geometric rule and net-gain training objective.

Use the actual starting report, then shift the reports cyclically by one drawing while leaving each gear itself in place. Change the input to the learned player, to the conditional estimate, or to both. Two prediction passes must agree before we commit proposals. Only then measure the alternatives. No group can share an evaluated drawing with another group, even under rotation.

### What happened during training?

The combined rule won on 59 of the 512 training gears. Supervision reduced the average loss against the soft labels but also reduced the number of strict wins. Both game continuations improved this count. The **uniform tester** came within three wins of self-play in every seed. These are in-sample policy scores, even though the transition rates and pair estimates come from other folds.

| Seed | Supervised wins | Uniform tester wins | Self-play wins | Self-play choices different from the combined rule |
| --- | --- | --- | --- | --- |
| 2731503 | 54 | 63 | 66 | 218 |
| 2731504 | 54 | 66 | 65 | 216 |
| 2731505 | 55 | 66 | 65 | 220 |

All three learned testers put the most probability on the **reverse moving start under torque** on every training gear. On average they gave that condition 75–76% of their probability. The tester can pick a different challenge for every drawing, but here its first choice never changed. The [one-challenge control](one-challenge.md) tests whether that preference alone can explain the designer’s performance.

The [training record](../reports/protected-fit.json) covers 1,536 updates and 24,576 presentations including 18,432 game examples. The Spark’s GPU used the original cached observations. Training and saving the 12 adapters took 386.73 seconds with peak device allocation of 7.92 GB. A CPU pass reproduced the average losses to within 8.89 × 10⁻¹⁶. The frozen predictions and order of examples matched Three Repairs exactly.

### Reproduce the protected training run

Use a checkout with the [earlier training receipts and cached prefix](three-repairs.md#fit-the-centered-adapters). Set `TOKENS` to the SHA-256 of `reports/launch-tokens.json`, `CK` to the checkpoint root and `CACHE` to the original Launch training prefix directory. Use a separate empty directory `TRAINED` for the new run.

```sh
fit=scripts/workshop/protected_fit.py
python "$fit" --fit --tokens "$TOKENS" --output "$TRAINED" --checkpoints "$CK" --cache "$CACHE"
python "$fit" --verify --tokens "$TOKENS" --output "$TRAINED" --checkpoints "$CK"
```

Use `--record` before `--verify` with no existing fit report. The [audit](../src/nanollm/workshop/protected_fit.py) compares each order of examples, the cached states, the frozen base predictions and the original observations with Three Repairs. It recomputes the losses of every training branch on CPU. The supervised edit distribution, the fixed estimate and the per-condition rewards must all differ from the previous run.

## Test the same proposed edits more closely

Reuse the drafts and four proposals from the matching reports. These are the pure geometry rule, the older centered self-play policy, the protected prior and protected self-play. Check every start at 5 fs and 1.25 fs with full-grid estimates and rebuilt inertia. On the first two drafts also use direct contact forces.

Count wins separately at each step. For the intersection score a start passes only if both timesteps succeed. An additional check requires no loss at either step and at least one *same* newly recovered start at both. These checks guard against a repair that wins only because the screen misplaced a failure. They describe short rigid-body simulations on one gear family.

### Does the wording match the reward?

The reused feedback report asks for an increase in total passes, even during protection training. The [instruction comparison](keep-every-pass.md) changes two sentences at inference to name the stricter goal. It keeps the same weights and marker positions. Its scores are separate from this comparison.

## What worked before repair?

The [two passes](../reports/protected-initial.json) on the [same drawings](../reports/protected-drawings.json) agreed on 262,144 starts. **216,224 passed**. The median gear passed 106 out of 128, with a range of 87 to 116. Every gear has at least twelve failures. The results below ask which failures a single edit could repair while keeping every success.

| Initial motion | Forward speed | Reverse speed | Forward torque | Reverse torque |
| --- | ---: | ---: | ---: | ---: |
| Moving | 32,768 | 32,768 | 28,301 | 25,885 |
| From rest | 32,222 | 31,723 | 21,126 | **11,431** |

Each cell counts successes in 32,768 launches at 20 fs. The reverse torque start from rest was the hardest. The trained tester focused on reverse torque while moving. These outcomes measure different things. A common failure in an original drawing can give the tester very few working starts to challenge after an edit.

To recover the table from the [initial masks](../reports/protected-initial.json.gz), group the pass bits by their positions modulo eight. In order they cover positive and negative speed while moving, speed from rest, torque while moving and torque from rest.

## How often did the designer change its mind?

On the 2,048 fresh drawings, the protected self-play ensemble chose a different repair from the combined rule **837 times**. The two game continuations, uniform tester and learned tester, disagreed with each other on only 178 drawings. Both used the same starting weights for each of the three seeds.

The first column compares each policy with the rule it uses before the neural correction, with the real observations throughout. The remaining columns count departures from that policy’s own first choice after replacing the observed launches with the next drawing’s report. The tooth pattern stays fixed. Each row counts drawings, with the three seeds combined before we count changes.

| Policy | Different from its rule | Shift model input | Shift rule input | Shift both |
| --- | ---: | ---: | ---: | ---: |
| Earlier net gain self-play | 441 | 271 | 0 | 271 |
| Protected supervision | 282 | 98 | 1,018 | 1,020 |
| Protected uniform tester | 810 | 339 | 456 | 577 |
| Protected self-play | 837 | 317 | 432 | 534 |

The earlier rule uses only the geometry. The protected rule alone changed its choice on 787 drawings when the report changed. The neural part matters too. Holding the rule’s estimate fixed and shifting only the report given to GPT-OSS-120B changed **317 choices** after self-play. This measures sensitivity to the input. We need the alternative outcomes to learn whether it helps.

Two passes on the Spark with the prompt groups in opposite order reproduced all [3,538,944 logits per pass](../reports/protected-choices.json.gz) exactly. The [submitted edits](../reports/protected-choices.json) and the originals specify 7,396 distinct drawings for the finer tests. We recorded them before simulating the alternatives.

## Have all alternatives been measured?

The [measurement record](../reports/protected-alternatives.json) covers all 48 one-tooth substitutions on each of the 2,048 drafts. That is **98,304 alternative drawings**. Each has 128 launches at the original 20 fs screen. Every one of the **12,582,912 outcomes** in the [compressed archive](../reports/protected-alternatives.json.gz) agreed in the second traversal. The original 262,144 starts stay separate.

The [protected policies](../reports/protected-choices.json), [fixed tester](one-challenge.md) and [explicit instruction](keep-every-pass.md) all submitted their answers before grading. These additional measurements also let us check whether *any* available edit could have won, independently of the one attempted by each policy.

## Did self-play protect more starts?

**The estimate won.** The protected self-play designer made 152 strict repairs in 2,048 attempts (7.42%). The estimate it started from made 185 (9.03%). They both won on 118. Self-play alone won on 34 and the estimate alone on 67. The paired difference was **−1.61 percentage points**, with a 95% interval from −2.59 to −0.63. The [scores](../reports/protected-starts.json) use 10,000 resamples of whole drawings.

| Method | More passes overall | More passes but lost a start | Strict wins | Net change in passing starts |
| --- | ---: | ---: | ---: | ---: |
| Original GPT-OSS | 896 | 839 | 57 | +282 |
| Single-tooth estimate | 1,465 | 1,367 | 98 | +5,169 |
| Nearby pairs | 1,633 | 1,511 | 122 | +6,975 |
| Earlier centered league | 1,641 | 1,526 | 115 | +6,932 |
| Frequency | 941 | 782 | 159 | +397 |
| Turnover penalty | 927 | 748 | 179 | +401 |
| Conditional transitions | 978 | 797 | 181 | +724 |
| Combined estimate | 998 | 813 | **185** | +854 |
| Protected supervision | 1,058 | 880 | 178 | +1,477 |
| Uniform tester | 956 | 805 | 151 | +760 |
| Protected self-play | 950 | 798 | 152 | +708 |

The earlier centered league had a different aim. It gained many more starts in total. Just 115 of its 1,641 net improvements protected every previous pass. Changing the training objective improved that count, but the combined estimate did better still.

**How much room was there?** Just 2,330 of the 98,304 edits won. A uniform choice would yield 48.54 wins in expectation. On 970 gears none could win. On 506 there was exactly one winning edit. An oracle with all 48 outcomes could have won on **1,078 gears**.

The self-play ensemble recovered 6,049 starts and broke 5,341. Its 152 strict wins accounted for 441 recovered starts. Giving only the neural correction a different gear’s report changed the winning set, with 13 wins lost and 13 gained. Shifting just the report used by the rule cost nine wins. Shifting both cost none in total and exchanged 27 in each direction. See the [paired decisions](../reports/protected-starts.json.gz) to follow individual gears. These are short, rigid 20 fs estimates.

## Which repairs survived both finer tests?

**Thirteen of the 152 self-play wins met the stronger requirement.** Another 39 edits qualified that had missed at 20 fs. We kept the proposed tooth fixed and reran the original and edited drawing at each timestep.

| Method | 20 fs | 5 fs | 1.25 fs | Intersection | Common gain with no losses | Also won at 20 fs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearby pairs | 122 | 127 | 122 | 83 | 58 | 21 |
| Earlier centered league | 115 | 115 | 119 | 84 | 60 | 19 |
| Combined estimate | 185 | 166 | 167 | 113 | 57 | 18 |
| Protected self-play | 152 | 161 | 163 | 106 | 52 | 13 |

Each entry counts drawings out of 2,048. The intersection includes only starts passing at both timesteps before the edit and only starts passing at both after it. This drops any original success unique to a timestep. The next column protects **every** pass at each timestep and requires at least one start that changed from failure to success at both. The last column counts how many of those repairs the initial screen found.

Even requiring a win at each timestep separately can mislead. Four self-play edits won at both but recovered different starts. A designer promising the same improvement needs the stricter test.

Of the 52 self-play repairs with a common gain and no losses, 32 also qualified for the combined estimate on the same drawing. Self-play alone won on 20 and the estimate alone on 25. The gap was **−0.24 percentage points** with a paired 95% interval of −0.88 to +0.39. The initial advantage for the estimate weakened. Neither method has a clear advantage on this check.

The [two simulations](../reports/protected-steps.json) disagreed on 20,325 of 946,688 matched starts (2.15%) across 7,396 distinct drawings. Each repair depends on 128 such starts before and after the edit. Our [saved launch masks](../reports/protected-steps.json.gz) reproduced all four counts in a separate set-based recount. Neither step size establishes the exact trajectory. The [sensitivity study](repair-sensitivity.md) varies the grid, inertia and integration step independently on the 229 unique wins by the estimate or protected self-play.

## What changed with direct contact forces?

We checked the first two drafts and all seven different proposals for them. **No method won on either gear at either timestep** using direct contact. This is a check on the measurements. Two drafts cannot rank four designers.

On the second draft the earlier centered league changed `0123212112012302` to `0123012112012302`. It replaced the fifth tooth, counting from the left. At 5 fs the estimated field gave seven gains without a loss. Direct forces gave five gains and two losses. Both lost starts completed the run but failed the settling requirement.

| Launch ID | Opening | Torque start | Direct result at 5 fs | Direct result at 1.25 fs |
| ---: | ---: | --- | --- | --- |
| 29 | 3 | Moving in reverse | Lost | No loss |
| 70 | 8 | From rest, forward | Lost | Lost |

IDs and openings start at zero. Launch 70 prevents this proposal from winning under either direct calculation. At 1.25 fs it gained seven starts and lost that one.

Across [all nine drawings](../reports/protected-direct.json) the 5 fs estimate gave 13 false passes and 17 false rejections against direct integration. At 1.25 fs the counts were 13 and 12. The two direct timesteps disagreed on 29 of 1,152 starts. The [saved summaries](../reports/protected-direct.json.gz) cover 2,304 integrations, each repeated in a second traversal. Both use rigid rotors.

## Try the Preserve questions

These 2,048 [AtomBench follow-up questions](atombench-transfer.md#preserve) use one edit and one binary score per gear. Every original success must stay a success, and at least one failure must become a success. A change from 109 to 112 passes can score zero if it breaks one of the 109.

Use Python 3.11 or later from the current checkout. This [standard-library example](../examples/benchmark/preserve_play.py) reads only the unedited measurements and original drawings when it writes prompts.

```sh
preserve() { PYTHONPATH=src python examples/benchmark/preserve_play.py "$@"; }
preserve show 0
preserve export preserve-questions
```

Give a competitor only `preserve-questions/questions.jsonl`. The file has 1,789,952 bytes and SHA-256 `f5c7954240cdf5dd22352cfd670a074c53717761d79d308387a661ff1ab0d051`. IDs run from `preserve.0000` to `preserve.2047`. Record the model version, tools, cost and decoding settings. Do not expose prior predictions or proposed repairs to the model.

Ask for a single JSON object with an integer `move` from 0 through 47. Append its ID outside the model. For example, `{"id":"preserve.0000","move":2}` changes tooth zero to the last available digit. A missing, malformed or duplicated answer gives zero credit and remains in the denominator. Only legal answers contribute to totals of starts gained or lost. The [instruction comparison](keep-every-pass.md) uses the same 128 readings but asks for scores at the query markers.

Save the submission as one JSON object per line in `answers.jsonl` before looking at the measured alternatives. Grade it from the repository root, then compare with recorded players.

```sh
preserve score answers.jsonl
preserve replay league
preserve replay league --mode explicit
preserve replay fixed --mode fixed
preserve verify
```

`score.wins` counts drawings with a strict repair. `score.rate` divides by all 2,048 drawings. Inspect `issues` before interpreting a low score. For example, submitting a single valid move leaves 2,047 missing answers in the denominator. The breakdown shows gains and broken starts even for unsuccessful edits.

`verify` checks all 50 saved combinations of player and input condition, then compares the best legal edit on each drawing with the exhaustive results. Only **1,078 drawings** admit any winning edit. The original and explicit league players each score 152. The fixed challenge scores 150. See the [comparison with the statistical estimate](#did-self-play-protect-more-starts).

The same current example and checkout reports reproduced these grades and the same question file on the Spark with three library sources, the source checkout, the [1.0.0 wheel and zipapp](https://github.com/NTitterton/atompile/releases/tag/v1.0.0). The example itself was added after that release.

## Keep the good starts

Get the [public Preserve Repairs archive](https://huggingface.co/datasets/nicktitterton/atompile/tree/preserve-repairs) with the [reader installation](data.md#install-just-the-reader). Use the current checkout to download the exact revision used here.

```sh
python scripts/download_experiments.py preserve-repairs
export ARCHIVE=artifacts/experiments/preserve-repairs
export MANIFEST=7e6f13b6cee0fd974b69f786539ef4738702009a28101642aaef187e994067af
```

For an attempt without answers, use `python scripts/download_tables.py preserve-repairs --table questions test --limit-mb 5 --out artifacts/blind`.

The Preserve Repairs edition separates the [benchmark questions](#try-the-preserve-questions) from every answer. To run a blind attempt, give the model only `questions/test`. The `id` identifies the question. The prompt includes the 128 observed starts on the original drawing. The edit indices run from 0 to 47 in tooth order. At each tooth skip the existing digit and enumerate the other three in ascending order.

The `training/train` rows cover the 512 earlier gears. Each includes the original and all 48 proposed sets of flags as hexadecimal strings, plus the withheld-fold scores, teaching targets and rewards. The low bit is opening zero, condition zero. Advance through eight conditions at each opening before moving to the next. Keep complete neighborhoods together when splitting. The `transitions/fit` and `interactions/fit` tables contain estimates for deployment on the separate test set.

After submitting a move, open `trials/test`. The original is action −1. Each change has a gain count, a loss count and the identities of all working starts. Compare a proposal with the original to see which starts it repairs. Unsuccessful proposals leave the drawing untouched.

```python
import os
from pathlib import Path

from atompile import preserve_repairs as preserve

db = preserve.evidence(Path(os.environ["ARCHIVE"]), sha256=os.environ["MANIFEST"])
print(preserve.ask(db, 0)["prompt"])

gear = next(preserve.games(db))
move = gear.play(0)
print(move["gained_codes"], move["lost_codes"], move["installed"])
print(gear.payoff()[0])  # training payoff for the eight possible challenges
```

For all 2,048 questions, supply a list of integer actions in question order to `preserve.submit(db, actions)`. It requires a valid action on every drawing.

`requests/test` contains the shorter model prompts. `predictions` separates the original reports, shifted reports, explicit wording and fixed-opponent players. `decisions` also records the combinations where only the estimate or only the neural model sees a shifted report. These splits refer to the same drawings. Count each drawing once in a paired comparison.

```python
observation = preserve.readout(db, index=0, case="explicit")
print(observation["prompt"], observation["logits"]["base"][:4])
print(preserve.replay(db))
```

The [CPU replay](../src/atompile/preserve_replay.py) regenerates the draw from the exclusions, recovers the conditional estimates and scores all the policies. It reads the saved measurements of the finer and direct checks. Repeating the physical calculations requires the simulator.

### Rebuild the Preserve tables

Run the [builder](../scripts/workshop/pack_preserve.py) after the measurements. For a new build use fresh output and receipt paths and set `MANIFEST` to the printed digest. With the published archive and receipts use just the verification command.

```sh
python scripts/workshop/pack_preserve.py build
python scripts/workshop/pack_preserve.py audit --sha256 "$MANIFEST"
python scripts/workshop/pack_preserve.py audit --sha256 "$MANIFEST" --verify
```

## Try the Preserve designer

Get the [Preserve Players adapters](https://huggingface.co/nicktitterton/nanollm/tree/preserve-players) with the current checkout and the [Preserve Repairs tables](#keep-the-good-starts). Use `CK` for your base model folder.

```sh
python scripts/download_experiments.py preserve-players
export MODEL=d3170fd6b5e3022415bd64d47302bf90ca53404f389c67d57205081f18933284
```

With the dataset alone, replay the designer from [saved scores on a CPU](../src/atompile/preserve_designer.py). Try the same drawing with the original instruction, the [explicit instruction](keep-every-pass.md) and the [fixed challenge](one-challenge.md).

```sh
reader=scripts/workshop/try_preserve.py
python "$reader" --archive "$ARCHIVE" --index 0 --manifest "$MANIFEST"
python "$reader" --archive "$ARCHIVE" --index 0 --manifest "$MANIFEST" --case explicit
python "$reader" --archive "$ARCHIVE" --index 0 --manifest "$MANIFEST" --policy fixed
```

The default `ensemble` averages log probabilities from three self-play seeds. `base` uses the frozen model. Choose `supervised`, `direct` or `league` and a seed for an individual designer. Here `direct` trains against the uniform tester. The fixed control uses condition 5 and gives the three-seed ensemble unless you supply a seed. Only the original prompts have fixed-control scores. The two instruction variants use identical observed starts. With `--case shifted` both the model and the conditional rule get the next drawing’s starts. That diagnostic cannot measure real-world repair success.

The returned `decision` includes the choice before and after the neural correction. `estimates.neighbors` estimates a change in net passes. `estimates.hazard` estimates the log chance of gaining a start while preserving all passes. The combined score `estimates.prior` also includes a term from the geometry. Never interpret these scores as a certificate. Run the proposed geometry and compare its actual set of working starts.

For a new request, supply a 16-digit drawing and its 128 launch flags as described in the [one-tooth example](launch-repair.md#choose-one-tooth-with-a-trained-player). Put them in `request.json` as `draft` and `passed`. With the full GPT-OSS-120B base and [CUDA environment](../AGENTS.md#checks), run the [live reader](../src/nanollm/workshop/preserve_designer.py). A single request may round differently from the original batch.

```sh
python "$reader" --live --model-sha256 "$MODEL" --checkpoints "$CK" --request request.json
python "$reader" --live --model-sha256 "$MODEL" --checkpoints "$CK" --archive "$ARCHIVE" --manifest "$MANIFEST" --index 0
```

### Rebuild the Preserve players

Run the [exporter](../scripts/workshop/export_preserve_players.py) with the training outputs and first prediction folders from the three studies. Use the variables in the experiment instructions below, [One Challenge](one-challenge.md) and [Keep Every Pass](keep-every-pass.md). In order, the three prediction folders hold the original and shifted runs together, the explicit wording and the fixed challenge. Start with new output and receipt paths. Set `MODEL` to the printed model SHA-256. When checking a published archive with existing receipts, use `--verify` for the audit and only the final replay command.

```sh
seal=$(protected_digest reports/protected-starts.json)
exporter=scripts/workshop/export_preserve_players.py
python "$exporter" build --models "$TRAINED" --fixed "$FIXED" \
  --predictions "$RUNS/first" "$TEXT/first" "$FIRST" --seal "$seal" --manifest "$MANIFEST"
python "$exporter" audit --model-sha256 "$MODEL" --checkpoints "$CK"
replay=scripts/workshop/replay_preserve_players.py
python "$replay" --model-sha256 "$MODEL" --checkpoints "$CK" --record reports/preserve-players-replay.json
python "$replay" --model-sha256 "$MODEL" --checkpoints "$CK" --verify reports/preserve-players-replay.json
```

The [audit](../src/nanollm/workshop/preserve_package.py) reconstructs both training runs and compares 5,849,088 raw scores with the data tables. The GPU replay checks 4,669,440 of these against GPT-OSS and the 15 new adapters. The rest belong to the old [centered controls](three-repairs.md#try-a-centered-designer), which ship separately.

## Repeat the experiment

Start in the repository root with the [native libraries, training requirements](../AGENTS.md#checks) and the [launch fields](neighbor-repairs.md#reproduce-the-experiment). Set `FIELDS` to the Indexed Motion cache, `RUNS` to an empty working folder, `NET` to the original [centered adapters](three-repairs.md#fit-the-centered-adapters) and `TRAINED` to the protected adapters above. Use the same checkpoint root `CK`. The commands use `validate` and `verify` for existing files. When generating new files, use `draw` before `validate` and `record` before each new `verify`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
protected_digest() {
    python -c 'import sys;from pathlib import Path;from atompile.fetch import digest;print(digest(Path(sys.argv[1])))' "$1"
}
trial=scripts/workshop/protected_trials.py
python "$trial" validate
PLAN=$(protected_digest reports/protected-drawings.json)
FIT=$(protected_digest reports/protected-fit.json)
trial_passes() {
    for phase in measure repeat verify check; do
        python "$trial" "$phase" --plan "$PLAN" --root "$RUNS/trials" --fields "$FIELDS" --workers 4 "$@" || return 1
    done
}
trial_passes --split initial
START=$(protected_digest reports/protected-initial.json)
```

The next two passes compute the same observations in opposite order. Shift the starting reports across the full 2,048 gears before splitting into groups. Every request uses a full batch. A fresh GPU process for each pass avoids carrying model state across traversals.

```sh
vote() {
    python scripts/workshop/protected_players.py "$@" --plan "$PLAN" --observed "$START" --fit "$FIT" --checkpoints "$CK"
}
vote tokens
vote predict --reference "$NET" --models "$TRAINED" --output "$RUNS/first"
vote predict --reference "$NET" --models "$TRAINED" --output "$RUNS/second" --reverse
vote verify --output "$RUNS/first" --repeat "$RUNS/second"
PICKS=$(protected_digest reports/protected-choices.json)
vote check --picks "$PICKS"
```

Before running the alternatives, publish the original proposals and any [one-challenge submissions](one-challenge.md#compare-the-same-proposals) being compared. The [CPU reader](../src/atompile/protected_choices.py) decodes the submitted scores as row-major float32 values from little-endian hex strings. `vote check` needs neither a GPU nor a model checkpoint. The [grader](../src/atompile/protected_results.py) keeps a separate column for every loss and recovery.

```sh
trial_passes --split alternatives --picks "$PICKS"
ALT=$(protected_digest reports/protected-alternatives.json)
python scripts/workshop/protected_results.py verify --plan "$PLAN" --observed "$START" --fit "$FIT" --picks "$PICKS" --alternatives "$ALT"
GRADE=$(protected_digest reports/protected-starts.json)
```

## Repeat both finer checks

The [replay](../src/atompile/protected_checks.py) keeps the originally submitted tooth on each gear. A passing proposal on the intersection can still have broken a start that worked at only one timestep. That is why we also check for zero losses at either timestep and a common gain.

```sh
recheck_protected() {
    kind=$1
    shift
    python scripts/workshop/protected_checks.py "$kind" "$@" --score "$GRADE" --workers 4 --root "$RUNS/$kind"
}
for pass in measure repeat; do
    recheck_protected fields "$pass" --fields "$FIELDS"
    recheck_protected direct "$pass"
done
recheck_protected fields verify
FINE=$(protected_digest reports/protected-steps.json)
recheck_protected direct verify --refinement "$FINE"
```

Use `check` in place of `verify` on the two replay commands to grade the saved masks and contact data without the large working folders. Running the whole calculation requires both traversals. The direct subset comprises only the first two drafts, regardless of measured performance.
