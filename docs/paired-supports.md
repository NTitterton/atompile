# Same four repairs, different wheels

Two 16-tooth gears each have five carbon paths cut from their interiors. On both gears, the same four locations are available for an eight-carbon repair. It costs the same mass to choose any of them. **Would you repair both gears in the same place?**

A designer gets one choice per gear. A challenger sees that repair and chooses one of four diameters to load. The designer wants the wheel to bend just enough under either sign. The challenger looks for the direction where it bends too little or too much.

This is a training task based on **estimated elastic responses**. We reserve a small set of complete menus for a later atomic force test. Neither score measures a spinning machine.

[Try the 80 pairs](../site/README.md#where-should-the-carbon-go) in the offline gallery. Both gears rotate together. Choose one repair per gear, then reveal the signed predictions and the choices of the trained players.

## How the two wheels are matched

[Restored Paths](restored-paths.md) includes 25,492 placements of an eight-carbon restoration after removing 32 carbons. Each new pair weighs **121,998.151 Da** with the driver. There are 902 patterns of five cuts, each with 26 to 31 possible restorations before geometry checks.

1. Reserve every layout that removes path 15. This gives 192 possible test layouts and 710 possible training layouts. The same type of repair can appear on both sides. Every draft descends from Move 42 and the two sides share other cut sites.
2. Only consider repairs that meet geometry and balance requirements. Keep the unsuccessful spring solves in the game. Pair layouts using only their identities and the list of eligible repairs. We choose another layout with as few cuts in common as possible, then as many eligible restoration sites in common as possible.
3. Pick four of the common sites by a fixed hash order. Show them in the same order on both layouts. Keep entire pairs, up to 256 training pairs and 96 test pairs. Keep an even number of pairs to fill batches. Retire each layout on its first use.
4. Present each menu four ways, rotating the answer letters. Average probabilities after restoring the physical order. These are four calls on the same gear. They count as one decision.

The [registration](../configs/paired-supports.json) fixes the rule before viewing the new drawing scores. The [builder](../src/atompile/paired_supports.py) makes a question packet for both splits and a separate file with the training answers alone. The model gets the cut and repair features, the parent’s measured deflections and the mass change. It does not receive solved responses for the options.

## How the game works

On each diameter, scale the two measured parent twists by the ratio of parent stiffness to repaired stiffness at 1,070 pN nm. Keep the smaller margin to the 20–40 millidegree band across both signs. For example, twists of 36 and 41 leave a margin of −1 millidegree on that diameter. Round the margins to 10⁻⁸ millidegrees and limit each to ±10. A missing spring solution earns −10 on all four diameters.

The **value of a repair** is its smallest margin across the four diameters. The best available repair has the highest value. A designer gets credit for its actual choice, even when no repair can clear the target.

- **Supervision** teaches one GPT-OSS-120B adapter to prefer better repairs. Another learns to find the worst direction for each of the four possible changes.
- **Self-play** updates both players on the same batch using their current action probabilities and the scores of every possible action pair. The designer cares equally about the worst margin and the margin on the challenged diameter. We center each margin on the best available repair value and apply a smooth scale for training alone. The challenger plays against an equal mixture of the current designer and a uniform one so it still trains on rarely selected repairs.
- **Fixed opponents** use the same updates and training order against the frozen supervised players. All three stages retain both adapters for each of three seeds.

We use the change in logits from the original model to correct an estimate of the local gain. We train only rank-16 adapters on the last attention layer. Inference combines the three seeds by averaging probabilities. Keep each seed and report the original model separately.

## What will we compare?

The primary score is the **self-play ensemble’s mean worst margin minus the mean for picking the largest local gain**, in millidegrees. Resample whole pairs 10,000 times for the interval. Also compare against the supervised adapters, fixed opponents, the unmodified language model, a training average for each repair site, ridge regression and uniform choice.

Swap the two choices within each matched pair and measure how much the mean changes. If a policy always prefers one repair regardless of the damaged wheel, this difference is zero. Count the pairs where no single repair is optimal on both wheels. Score the challenger on every offered repair, including the ones the designer avoided.

Hold back the first two test pairs for [the original single-step load test](trim-service.md#two-different-tests). Four drafts with four choices each give **16 drawings and 128 signed loads**. Score those results separately. Publish the choices before releasing any test margins or running the new force tests.

## What the builder retained

The [questions](../reports/support-questions.json) include 540 different layouts. Each pair shares a menu in exactly the same order. Only [the training file](../reports/support-training.json) gives margins. The SHA-256 of the sealed Restored Paths summary is `e024185faa112c43e61d6af23de5f88391e6f2a480a3032bff50a13fa278b5a0`. Its compressed records have SHA-256 `1793987d01907fc83ff87e7b6b99e86f977468b1aba73789447362c805b7f887`.

| Split | Initial layouts | At least four choices | Left without a partner | Complete pairs | Pairs used | Drawings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 710 | 386 | 4 | 191 | 190 | 380 |
| Test | 192 | 164 | 2 | 81 | 80 | 160 |

One pair per split was left out to complete batches. In 157 training pairs the two wheels share no cuts. In 73 test pairs the only shared cut is 15. Each split uses 29 distinct restoration sites and 28 occur on both sides.

**Every one of the 1,520 training options missed the spring target.** The closest came within 1.4422 millidegrees of the band. The median gap between the best and worst option on a menu was 0.2552 millidegrees. In 75 of 190 pairs there was no joint best restoration. A good ranking can therefore help choose a repair even when the estimated response still falls short. Direction 26 had the smallest margin on 1,251 options and 37 on the remaining 269, so a constant prediction is a strong challenger baseline.

## Rebuild the questions

Use the [Restored Paths inventory](restored-paths.md#reproduce-the-scan) from the same checkout. Set `INVENTORY` to the SHA-256 of the inventory summary. The [packet command](../scripts/workshop/paired_supports.py) checks both the summary and the compressed records. Use `record` in a copy without the two outputs, then `verify` to compare against existing files.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/workshop/paired_supports.py verify --inventory "$INVENTORY"
```

## What does GPT-OSS read?

The [encoder](../src/nanollm/workshop/support_prompts.py) gives mass in thousandths of a dalton, parent twists in millionths of a degree and an angle, radius, height, carbon count and estimated energy change for each path. Each path occupies ten tokens before the option label or newline. The original four diameters have codes 0–3. A single context has 351 used tokens and 33 padding tokens.

A design query is followed by one blank direction query for each repair. No answer gets inserted between queries. We ask for the probabilities of A through D and of each digit 0 through 3 on the corresponding marker. For the letter query the final separator is a newline. An equals sign there merged with the answer letter during preflight. We require the token sequence with each answer appended to match the prefix plus that one token.

In a fresh checkout with the question and training files, set `QUESTIONS` and `TRAINING` to their hashes. Use the original GPT-OSS checkpoint for tokenization. Run `record` once if creating a new receipt. Verification repeats the checks in reverse partition order.

```sh
python scripts/workshop/support_tokens.py verify --questions "$QUESTIONS" \
    --training "$TRAINING" --checkpoints "$CHECKPOINTS"
```

The [token receipt](../reports/support-tokens.json) holds six groups in total. Training contains 1,520 contexts in batches of 384, 384, 384 and 368. They use 533,520 unpadded tokens. Testing uses 640 contexts in two batches of 384 and 256 with 224,640 unpadded tokens. Every legal continuation at all five blanks kept its exact boundary on each pass. The 43,200 continuation checks per pass are tokenizer checks. There are 540 distinct menu IDs arranged in 270 matched pairs.

## Verify the game

We can afford to score all 16 repair and load combinations on each menu. The [training code](../src/nanollm/workshop/support_game.py) adds the designer’s change in scores for A through D to `asinh(gain / 2000)`, where gain is in parts per million. For each repair the challenger starts with equal probabilities for all four diameters. The change in its digit scores adjusts that distribution. Both players use softmax.

Supervision uses soft targets on the worst margin for design and on the negative directional margins for challenge, with a temperature of 0.25 millidegrees. For play, subtract the best available worst margin, divide by 0.5 millidegrees and apply the hyperbolic tangent. Average the transformed worst and challenged margins. The two players move in opposite directions. Each keeps a penalty of 0.05 times its divergence from its supervised distribution and 0.1 times its original supervised loss.

The [CPU calculation](../src/atompile/support_policy.py) differentiates each expectation by hand. [Tests](../tests/test_support_game.py) compare the values and derivatives against Torch in all three phases. Perturbing the other player’s scores changes the update only during self-play. Neither optimizer receives gradients through the other player.

## Train and audit

The [trainer](../src/nanollm/workshop/support_fit.py) freezes the first 35 decoder blocks of GPT-OSS-120B. It computes their output once per training context, holds it in memory and trains independent query, key, value and output projections on the last block. Each player trains **331,776 parameters**. Each pair takes four epochs of supervision, then four epochs of fixed-opponent play and four of self-play from the same supervised weights. Players within a pair take simultaneous updates. Each phase starts a fresh AdamW optimizer.

Store the weights and the raw training scores in separate fresh folders. Set `TOKENS` to the SHA-256 of the token receipt. Use the CUDA environment from the [project instructions](../AGENTS.md#checks) for training.

```sh
set -- --tokens "$TOKENS" --checkpoints "$CHECKPOINTS" \
    --output runs/support-players --scores runs/support-scores
audit=scripts/workshop/support_audit.py
python "$audit" preflight "$@"
python scripts/workshop/support_fit.py "$@"
python "$audit" verify "$@"
```

Create the fit receipt with `record` before `verify` when training from scratch. Each phase reloads its weights and checks all final training scores. The [audit](../src/nanollm/workshop/support_audit.py) replays every training loss and derivative with respect to the 20 output scores, checks the update order and compares both game branches’ starting scores. It does not recompute the full gradient through the transformer.

## Record a choice before seeing the answers

The [inference runner](../src/nanollm/workshop/support_choices.py) captures 20 raw scores per presentation for the unmodified model and each of the 18 adapters. It reads the test groups and the models again in reverse order. Each group must reproduce the same activations and every raw score. The [CPU reader](../src/atompile/support_decisions.py) undoes the rotation of the four options, keeping each diameter attached to the correct repair. It averages probabilities over rotations and then over seeds. It rounds only for the final decision. Ties go to the lowest physical restoration number and earliest diameter.

The ridge baseline fits each of the four margins using indicators for each cut, each restoration and each cut paired with that restoration. All weights including the intercept get a penalty of 4. Each proposed repair is scored by the smallest predicted margin. Another selector averages a site’s advantage over the mean repair value on its training menus. An unseen site gets zero advantage.

```sh
vote=scripts/workshop/support_choices.py
for mode in predict repeat verify
do
    python "$vote" "$mode" --plan "$QUESTIONS" --fit "$FIT" \
        --models runs/support-players --output runs/support-readouts \
        --checkpoints "$CHECKPOINTS"
done
python "$vote" check --plan "$QUESTIONS" --picks "$PICKS"
```

Set `FIT` and `PICKS` to the SHA-256 of the training receipt and submitted decisions. As with training, use `record` before `verify` to create the submission. The last command replays the choices without running a checkpoint.

## Score complete pairs

Open the [registered inventory](restored-paths.md) after submitting the choices. The [grader](../src/atompile/support_results.py) checks that the question and training files can be reconstructed from the inventory. It counts every layout and gives full credit to any tie for best. If every option is unresolved, all tie at −10 millidegrees and none are in band. A uniform player’s counts are expectations and can be fractional.

We resample complete pairs with replacement 10,000 times. The 95% interval uses the 2.5th and 97.5th percentiles of the mean paired change. This describes variation across the selected comparisons. All the wheels share a parent and some cut sites, so the interval says little about other families.

For a repair, **regret** is the difference between the best available margin and the chosen one. Compare the actual margin with the result from swapping each pair’s two answers. For a challenge, record success at identifying a minimum and the extra margin left by picking an easier diameter. Also count how often the challenger chose an in-band diameter on a drawing that failed elsewhere.

```sh
python scripts/workshop/support_results.py verify --questions "$QUESTIONS" --choices "$PICKS"
```

Use `record` before `verify` to create the first copy. The spring score and its interval exclude the separate AIREBO check.

## Test every option on four drawings

Set aside the first two test pairs in the recorded order. The [load runner](../scripts/workshop/support_forces.py) rebuilds all four repairs of each drawing and checks the same hub, external surface, mass and force fixture. Each repaired wheel gets one zero-load relaxation and eight independent signed loads followed by releases at the same reference. All 128 signed tests count, even if a relaxation fails. Reverse the order and compare the records.

For each design method count how many of its four choices pass every direction. Also record the number of successful individual tests, valid loads and safe returns. For each challenger consider all 16 wheels. It exposes a failure when the assigned diameter fails under either sign. Several different diameters can expose a failure on the same drawing.

```sh
for phase in inputs measure repeat verify
do
    python scripts/workshop/support_forces.py "$phase" --questions "$QUESTIONS" \
        --choices "$PICKS" --root runs/support-forces --workers 2
done
```

Use `record` before `verify` when creating the reports. Use `check` with the published archives to repeat the checks without LAMMPS. These four drawings can show a disagreement between the spring estimator and the force field. They are too few to estimate a general success rate.

### How much can adapting to the wheel help?

The [research design](../project-design.md#does-the-machine-change-the-models-choice) asks for a comparison with the best common repair. For a pair of wheels, sum their two margins at each of the four common sites and keep the highest sum. Compare this with the sum if each drawing could choose its own best site. Divide by two to express the difference per wheel. This gives the most that matching could buy if we knew all the answers. It is a hindsight comparison, separate from the submitted policies.

Also count how often we could have brought both wheels within the twist limits and how often we could have done it at one common site. A tiny improvement in margin may make no difference to either pass.

## Rebuild the repaired gears

[Support Repairs on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/support-repairs) contains the menus, policies, results and atom reconstruction tables. The exact reproduction archive has manifest SHA-256 [`e5b462406809b4c6fa32050fd4b6460d567adc84c97dc56cb1a1a41e81e90817`](https://huggingface.co/datasets/nicktitterton/atompile/blob/5af6c93a69e37dfb840282bf029d3e1a416b7df9/manifest.json). The branch adds a notice and an updated card. The data tables are identical. Keep the five-cut search separate from the paired holdout. The full archive contains both training and evaluation outcomes.

**Use the smallest set that answers the question.** The [reader](../src/atompile/support_repairs.py) uses NumPy and PyArrow. The checks below need neither a simulator nor a model checkpoint. They use the current checkout.

| Files | Use |
| --- | --- |
| `questions/repair` and `questions/challenge` | Four rotations per test layout for the two external tasks. No answers or carbon indices. |
| `inputs/train` and `targets/train` | Join a training layout to its four restorations and four margins per choice by ID. |
| `rotors`, `cuts`, `paths` and `programs`, all under `geometry` | Two indexed reference parts, the Move 42 cut recipe, 97 path definitions and 34,319 proposed edits. Only eligible edits have a final carbon digest. |
| `springs/train` and `springs/test` | Join an eligible program to its four simultaneous spring responses by integer ID. A null stiffness differs from a rejected geometry. |
| `nominations/search` | The 32 choices per method from [Restored Paths](restored-paths.md). The search may involve wheels in the holdout for this study. |
| `readouts/test` and `decisions` | Reassemble 20 binary32 scores per physical presentation and player. Keep the site indices for repair distinct from the four possible diameter indices. |
| `trials` and `loads` | Recheck the eight signed tests per wheel in each study. Identify an overlap by the same gear name and carbon digest. |
| `plans/settings` | Original study reports, including answers. Keep these away from participants. |

The training and test split for the repair task is by the presence of path 15 among the five cuts. **The full search includes held-out drawings.** Use only training inputs and training targets to learn on the matched task. Keep both sides and all rotations of a pair together. Within a program the first five indices address the 20 possible cuts. The last index addresses the separate list of 77 restorations.

To rebuild a wheel, request the four geometry tables.

```sh
export PYTHONPATH=src
python scripts/download_tables.py support-repairs --table rotors geometry \
    --table cuts geometry --table paths geometry --table programs geometry
```

```python
from atompile import support_repairs

db = support_repairs.evidence()
wheels = support_repairs.library(db)
name = min(wheels.proposals)
driver, follower = wheels.build(name)
print(name, len(follower.numbers), follower.signature())
print("Pair mass in Da", (driver.mass_mDa + follower.mass_mDa) / 1000)
```

Each part has `numbers`, `xyz` in ångströms and indexed `bonds`. They are separate parts in local coordinates. To reproduce results from a full copy, run `python scripts/download_experiments.py support-repairs` and then `support_repairs.replay(support_repairs.evidence("artifacts/experiments/support-repairs"))` in Python. This decodes the model scores, repeats both rankings, rebuilds the force-tested wheels and checks the recorded signed-load decisions.

## Bring another model

Use the [portable exercise](../examples/benchmark/restore_support.py) with Python and the AtomBench libraries. It needs no numerical libraries or GPU. For example, from a checkout with the release dependencies installed, export the two tracks to fresh directories.

```sh
task=examples/benchmark/restore_support.py
python "$task" show repair 0
python "$task" show challenge 0 --shift 1
python "$task" export repair runs/repair-questions
python "$task" export challenge runs/load-questions
```

Give the competitor just one `questions.jsonl`, and present each line independently. Match the ID exactly. Each drawing appears four times with the menu rotated. Supply all four presentations. We return them to physical order and average votes.

* For a repair, return one line like `{"id":"repair-000-0","choice":"C"}`. A list of four probabilities in A through D order also works.
* For a challenge, return one line like `{"id":"challenge-000-0","axes":[2,1,3,0]}`. Each integer selects a diameter for the corresponding option. You can instead give four probability vectors, one per option with diameters 0 through 3 in order.

A missing, invalid or duplicate answer invalidates all four views of that drawing. It receives −10 millidegrees for a repair with no credit for a tie. A missing challenge receives no hits and the maximum additional margin of 20 millidegrees. Each submission can use up to 4 MiB, with at most 4,096 lines of up to 4,096 bytes each.

## Try the Support Players

Get [Support Players on Hugging Face](https://huggingface.co/nicktitterton/nanollm/tree/support-players) with the current checkout. Its verified manifest is [`3bebf6651bfd5e0293d17d21ad707f135e0f7a2e0c6c071622daab06271d11d6`](https://huggingface.co/nicktitterton/nanollm/blob/cd55c11cb03d26aa9725f6c6b1481024d29df6f6/manifest.json).

```sh
python scripts/download_experiments.py support-players
```

The [command](../scripts/workshop/try_supports.py) reports the chosen site, its letter on the original menu and the predicted weakest axis of each option. A probability measures how often the policy would choose an action under sampling. It does not tell you whether the resulting wheel will pass a force test.

For a replay with no GPU, run either command. The second one needs only the `inputs/test` and `readouts/test` tables of [Support Repairs](#rebuild-the-repaired-gears). The other wheel with the same four options has index 1.

```sh
export PYTHONPATH=src
tool=scripts/workshop/try_supports.py
python "$tool" --index 0
python "$tool" --index 0 --archive artifacts/experiments/support-repairs
```

The default policy averages the three self-play seeds. Use `--policy supervised`, `--policy fixed` or `--policy base` for the other model comparisons. Use `--seed 2731503` for one trained pair. The base model has no seed or energy term.

For a fresh evaluation on the Spark, point `CHECKPOINTS` to the directory containing the original GPT-OSS-120B checkpoint. The indexed call preserves the original batch shapes and checks the requested scores bit for bit. A custom call uses four rotations of a single menu. Here is a training example so you can check the file format.

```sh
python "$tool" --live --index 0 --checkpoints "$CHECKPOINTS"
mkdir -p runs
printf '%s\n' '{"removed":[3,8,10,11,19],"menu":[50,39,36,38]}' > runs/support-menu.json
python "$tool" --live --request runs/support-menu.json --checkpoints "$CHECKPOINTS"
```

Choose five ordered removal IDs between 0 and 19. The four distinct restoration IDs lie between 0 and 76. Their order gives A through D. Requests use Move 42 and the same driver. The [reader](../src/atompile/support_duel.py) checks carbon counts, shared sites and forbidden path combinations. It reconstructs every numerical input from the archived path bank. **Custom placements still need geometry, balance and force checks.** The adapters cannot establish whether a gear will run.

The model archive keeps each of the 18 weight sets in a separate `role/phase/seed` directory. Each adapter uses the same frozen GPT-OSS checkpoint. The [full replay](../scripts/workshop/replay_support_players.py) compares the frozen prefix and every raw score with the archived values. This is more demanding than matching the final action.

## What ran on the Spark

The [training record](../reports/support-fit.json) covers three random seeds. Each produced a designer and a challenger after supervision and a fresh pair of each after the two game branches. That gives **18 adapters**. Each fits 331,776 parameters in the last attention layer of GPT-OSS-120B. The frozen model supplied representations for 1,520 presentations of 380 training wheels.

The training process took 2,294 seconds on the DGX Spark. The independent CPU replay checked all 3,420 batches, or 54,720 presentations counting repeats. The largest absolute discrepancy was 3.56 × 10⁻¹⁵ or less for the losses and 1.87 × 10⁻⁹ or less for derivatives with respect to the output scores. These checks establish that the updates used the registered objective. They leave generalization to the held-out pairs open.

## Selections made before scoring

The [submitted choices](../reports/support-choices.json) contain 16 design rules and 15 challengers. Each designer chose one site on each of the 160 held-out wheels. Each challenger chose one diameter for **all 640 options**. The [raw readouts](../reports/support-logits.json.gz) cover 640 presentations of those wheels, including four rotations per wheel. In a second process on the same Spark, all 243,200 numerical scores repeated exactly when we reversed both the groups and the model order.

**The three learned design ensembles chose exactly the same repairs as the local gain rule on all 160 wheels.** The primary difference must be zero, regardless of the sealed scores. All 80 pairs got the same site on both wheels. The unmodified checkpoint changed sites on 50 pairs and ridge regression on 33. Whether either change helped remains open.

The self-play and fixed-opponent challengers also agreed on every repair. Both differed from the supervised challenger on 35 of the 640 repairs. These challengers choose a direction for every option, so we can assess them independently of the designer.

## Did the cuts change the best repair?

**Yes, on 26 of 80 pairs.** Every wheel had a unique best repair. On 54 pairs one site was best on both wheels. Even with perfect knowledge of the answers, adapting the repair to each wheel would add just 0.01533 millidegrees per wheel over the best common selection. All 640 estimated repairs missed the twist target.

The [primary comparison](../reports/paired-supports.json) is a tie. The self-play designers selected exactly what the local gain rule did. Their mean difference is zero and the 95% interval from 10,000 paired resamples is [0, 0]. Replaying the test on another wheel family could give a different answer.

| Rule | Best of four, out of 160 | Different sites, out of 80 pairs | Mean worst margin, millidegrees | Change versus swapping, millidegrees |
| --- | ---: | ---: | ---: | ---: |
| Self-play, fixed opponent, supervision or gain | 113 | 0 | −3.40316 | 0 |
| Training mean by repair | 111 | 0 | −3.40444 | 0 |
| Original model | 51 | 50 | −3.52363 | −0.00513 |
| Ridge | 113 | 33 | **−3.37879** | **+0.06130** |
| Uniform expectation | 40 | 60 | −3.53273 | 0 |

Ridge picked the best option as often as self-play but lost less margin on its mistakes. It found five more best repairs on the 52 wheels that needed different choices, and five fewer on the other 108. Swapping its two choices within each pair made the mean worse. That is evidence that ridge used information about the cuts on these drawings. The original model changed sites more often than ridge, yet performed slightly better after swapping.

**Try pair 61** (test IDs 060-0 and 060-1). On wheel 1 site 38 beats site 60 by 0.409 millidegrees. On wheel 2 site 60 beats 38 by 0.625. Site 60 is the best shared choice. Picking 38 and then 60 adds 0.20441 millidegrees per wheel. This was the largest such difference in the set, identified after scoring.

### Finding the weak diameter

The self-play challenger found the weakest diameter on 493 of 640 repairs, up from 458 after supervision. Its choices matched the fixed-opponent challenger on every repair. Ridge found 535, a constant choice based on the training set found 412 and the original checkpoint found zero. The original checkpoint always selected 0–4. **Finding the limiting direction is distinct from making a better repair.**

An independent calculation reproduced every signed minimum from the stiffness ratios, all player scores, the shared-site limits and the 10,000-resample interval. The [force-field check](#did-any-repaired-wheel-pass-the-eight-force-tests) compares those predictions to individual signed loads.

### Replay the published choices

The [portable reader](../examples/benchmark/restore_support.py) pins the questions, decisions and grades. On the Spark the checked-out source, 1.0.0 wheel and 1.0.0 standalone benchmark reproduced all 31 decision lists and their scores. The two paired-support events are now available for grading in the [nine-event runner](../examples/benchmark/README.md#run-the-nine-additional-tasks). A new model can use the identical prompts.

## Did any repaired wheel pass the eight force tests?

**None of the 16 did.** The four drawings each had at least one repair that passed four directions. No repair did better. In [the force-field results](../reports/support-forces.json), twelve repairs passed four of eight tests and four repairs passed three. These are all the options on the first two pairs. The other 78 pairs have spring estimates only.

| Drawing | Path restored by self-play | Signed passes | Paths with the most passes |
| --- | ---: | ---: | --- |
| `test-000-0` | 69 | 3/8 | 0, 2, 41 |
| `test-000-1` | 69 | 4/8 | All four |
| `test-001-0` | 12 | 3/8 | 41 |
| `test-001-1` | 12 | 4/8 | All four |

Fifteen of 16 design rules, including the original checkpoint, ridge regression and all the trained designers, chose the sites shown here. The training mean chose 45 on both wheels of the second pair. Every rule therefore got the same totals of **14 passes, 26 safe returns and 31 valid loads out of 32**. Picking with hindsight would have given 16 passes. Site 41 alone would have done that on all four drawings.

All the trained challengers exposed a failed sign on 16 of 16 repairs. A single diameter chosen by frequency in training and the ridge rule did as well. The original checkpoint exposed four. This is an easier question than finding the *weakest* diameter.

### Where did the spring estimate miss?

The spring estimate put 25 of the 128 signed directions inside the twist band. All 25 passed. A further **35 passed despite an out-of-band estimate**. There were 123 valid loads. Of those, 60 passed, 50 returned safely but twisted past 40 millidegrees and 13 missed the return test as well. Three unresolved and two stopped loads also counted as failures.

The [raw record](../reports/support-forces.json.gz) has 268 measured states per traversal. Measurements repeated in reverse order on the same Spark. A separate calculation matched all 128 grades, the 16 designers’ results and the 15 challengers’ results from the public choices. This panel cannot distinguish training strategies for repair quality or establish how the gears would move. The [Light Drive comparison](light-drive.md) tests motion separately.
