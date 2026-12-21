# Comparing the two checkpoints

Protocol frozen on 2026-12-19 before fitting either checkpoint. The [recipe](../configs/comparison.json) specifies seeds, loss weights and sizes. The primary question is which model to continue training on one DGX Spark. Both use their public releases at [pinned revisions](../configs/models.json). The initial trial is a capacity-matched **output adaptation**. This protocol does not rank their abilities at open-ended chat, long reasoning or unconstrained structure generation.

[Thinking Machines' Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) is a pretrained model with 26.4B parameters. Its standard three passes over the looped layers give 5.4B active parameters per token when repeated use is counted. The study uses text input only. [OpenAI’s GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) has already undergone post-training. It has 117B parameters with 5.1B active. The similar counts of active parameters mask different computations, tokenizers, starting objectives and memory formats. We compare how the two public checkpoints adapt to a particular set of tasks. We cannot isolate a causal effect of model size or post-training.

## Experiment

1. Freeze a single set of physics questions and machine briefs. Hold out reduced compositions, complete shafts and complete driver–follower pairs. A component can appear in multiple pairs. Compare signed torque, both directions of mounting error and overloads only on independent pairs during selection. Do not use final test outcomes to select the model.
2. Run the entire frozen model once on each prompt with its own native formatting. Use direct completion for Inkling 2 Mini Base and a Harmony final channel for GPT-OSS-120B. Both answer with one token. Check all legal codes against both tokenizers. The model sees one trial measurement for a gear. No winning codes, rewards or extra candidate measurements enter the prompt.
3. Optimize a rank-64 LoRA on the language output projection. Use the same training examples, number of epochs, optimizer and random seeds on each side. Use categorical loss over the legal response set plus a full-vocabulary cross entropy term. Only answer positions are supervised. Measure validation every epoch. Supervision for either machine is the code maximizing **nominal** utility, with a fixed tie break. The stress suite stays outside the target.
4. Select the best supervised epoch for each seed by the score below. Take the arithmetic mean over seeds for each model. Continue the higher mean through additional training and self-play. In an exact tie prefer lower measured forward time. Keep both sets of validation curves and pretraining controls. Report small margins as such. Multiple validation passes can inflate this estimate.
5. For self-play use fresh training-family briefs. Sample each competitor independently from the current policy and either itself or a prior snapshot. Each receives opposite rewards. The reward is a function of their difference in stressed utility. Center policy-gradient returns within a prompt, regularize to the supervised checkpoint and rehearse atom tasks. Evaluate both greedy choices and a fixed allowance of five simulator calls. Pick a checkpoint by validation, lock it, then run the final tests on seen-size and extrapolation cases.

## Primary score

For each machine brief the scalar utility is 25% nominal, 25% mean and 50% minimum over simultaneous perturbations. It lies in [−1, 1]. Normalize the greedy utility to [0, 1] as (1 + utility) / 2. Average within each geometry then across geometries. Average science accuracy equally across the six question types. Combine these as **45% gears, 35% bearings and 20% science**. This puts priority on finding good designs with a single proposal. Verification-assisted selections, feasibility, per-task accuracy, invalid probability, regret to enumeration and moving-load checks are secondary diagnostics.

Random legal actions, the unadapted model, a central gear placement and a bearing gap rule are controls. Report nominal imitation separately from best robust behavior. A single feasible point in a static conservative model never establishes reliable dynamic transmission. The 32-tooth wheel is absent from both training and validation.

## Result on the Spark

[Verified selection record](../reports/comparison.json) · [Paired sensitivity](../reports/paired-comparison.json) · [Controls](../reports/trial-controls.json)

| Checkpoint | Prompt tokens | Forward time | Unadapted | Three-seed mean ± SD | Gears | Bearings | Science |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 5,484,284 | 3,109 s | 0.4628 | **0.4570 ± 0.0183** | 0.4033 | 0.6007 | 0.3263 |
| Inkling 2 Mini Base | 4,126,329 | 4,448 s | 0.3202 | 0.4367 ± 0.0050 | 0.3462 | 0.6016 | 0.3518 |

**GPT-OSS-120B advances.** The mean difference was 0.0203. Each of the three paired optimizer seeds favored it, by 0.0328, 0.0265 and 0.0016. Reweighting whole geometries and compositions and resampling paired seeds gave a 5th–95th percentile range of 0.0062 to 0.0358 for that lead. Only two validation pairs and seven shaft types inform the mechanical comparison. This trial compares deployed checkpoints under their own inference paths, including Inkling's [batch sensitivity](../reports/inkling-mask.json).

The projection update improved Inkling markedly. GPT-OSS's mean slipped 0.0058 below its own starting score. In the strongest GPT-OSS seed one action accounted for 449 of 512 gear proposals. The mean greedy utility benefit over shuffling proposals within each geometry was 0.0106 for gears and −0.0028 for bearings. The next stage should be judged against the unadapted policy and simple fixed designs as well as the other checkpoint.
