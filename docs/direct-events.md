# Can the trained players answer the public questions?

A person can download the [AtomBench questions](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-prompts), give them to a model and send the answers to a [public scorer](../examples/benchmark/README.md#run-the-nine-additional-tasks). Our original players see their own encodings. Several also start with a mechanical estimate and learn how to correct it. How much of what they learned survives when we take away those extra steps?

The [registered comparison](../configs/direct-events.json) puts frozen GPT-OSS-120B, that same checkpoint with 63 task adapters, and the frozen Inkling-2-Mini-Base model on the same nine tasks. This is a **public practice comparison**. The questions have already been released. Some outcomes were known before the protocol was written. Keep these drafts out of a fresh test of generalization.

## Which result matters most?

In [Inspect Design](one-inspection.md) each player sees an original gear and 128 launch grades. It chooses one of 48 edits to a single tooth. **A win requires a new pass and no lost passes.** On the same 2,048 drafts, how many more wins does the three-seed self-play vote get than the original GPT-OSS model? Report wins gained and lost on the same drafts, the net change and an exact two-sided sign test on the differing win indicators.

The other eight events address different questions. Report each in its original units. Count 80 pairs for the support questions and 196 wheels for the signed load questions. The four rotations used by each of those tasks provide four views of one answer. Direct torque bids and bids computed from probabilities share four wheels. Treat a win on either as a result on those wheels only.

## What did the public questions measure?

[Open the model comparison](../examples/benchmark/models.html) locally to see which individual starts each repair gained and lost. Try **Only A** and **Only B** to step through the 12 cases that decided the main comparison. Change the players to compare any of the 14 submissions for that event. The [rebuild instructions](../examples/benchmark/README.md#compare-two-players-offline) reproduce the [page digest](../reports/model-board.json).

**The self-play vote repaired 67 drafts. Frozen GPT-OSS repaired 71.** On 63 drafts both earned a strict win. Self-play gained four wins and lost eight, a net change of −4 in 2,048 attempts. The exact two-sided sign test on the 12 disagreements gives *p* = 0.3877. The edits differed on 201 drafts. There is little evidence of an advantage for either player here.

The [full results](../reports/direct-events.json) cover 126 submissions and 126,336 replies. All were valid under the constrained choice rules. The first two columns of scores use the frozen models. Each remaining column combines three GPT-OSS training seeds using the rule for that event. Higher is better except on Sign Forecast.

| Event and unit | Inkling | GPT-OSS | Supervised | Fixed opponent | Self-play |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inspect Design · strict wins in 2,048 | 50 | 71 | 67 | 67 | 67 |
| Inspect Test · failures found in 98,304 | 903 | 1,245 | 7,083 | 941 | 1,015 |
| Preserve · wins in 2,048 | 66 | 63 | 54 | 51 | 52 |
| Sign Forecast · mean squared error ↓ | 0.393294 | 0.224645 | 0.310652 | 0.265476 | 0.263068 |
| Sign Inspect · weighted error exposed | 0.175181 | 0.183769 | 0.183879 | 0.185757 | 0.185837 |
| Support Repair · mean worst margin, millidegrees | −3.399749 | −3.401038 | −3.404515 | −3.404515 | −3.404515 |
| Support Load · weakest directions in 640 | 0 | 0 | 412 | 412 | 412 |
| Torque Bid · mean credit, pN nm | 0 | 0 | 0 | 0 | 0 |
| Torque Forecast · mean credit, pN nm | 0 | 0 | 0 | 0 | 0 |

**The designers made very few distinct choices.** Inkling used two of 48 possible edit numbers and chose zero on 2,034 drafts. Both frozen GPT-OSS and the self-play vote used six numbers. They selected edit 42 on 1,190 and 1,189 drafts respectively. A preference for the same number can still change different atoms on different gears.

In the [original inspection experiment](one-inspection.md#did-the-trained-players-repair-the-gear) the self-play designer earned 193 strict wins, and the tester found 48,935 failures. Those players used their own input format, a learned estimate from earlier gears and corrections from the model. This comparison changed all three at once. A [follow-up comparison](edit-readout.md#what-accounts-for-the-extra-wins) isolated the largest change. The historical estimate alone earned 203 repairs, and adding the self-play correction on the public prompt earned 199.

The weakest-direction task shows a clear change after supervision. All three adapted votes found 412 of 640, even though the two frozen models found none. Finding a weak direction and repairing a support are separate abilities. The repair margins stayed negative on average. All 14 direct bidders abstained on all four wheels. Only one bid from a forecast was positive, a failed 1,050 pN nm attempt by frozen GPT-OSS. The zeroes have different explanations, and four machines give little information about transfer.

## How to submit without a parser

Use the exact user text from the [question archive](atombench-data.md#nine-more-tasks). Apply each checkpoint’s [native completion template](../src/nanollm/posttrain/text.py). Insert fixed answer markers on the assistant side. Read the next-token logits at all markers in a single causal forward pass. Later markers see the earlier blanks without any chosen token. This measures constrained decisions. Free generation, reasoning traces and JSON syntax are outside this comparison.

| Task | Per prompt | Adapter used on GPT-OSS |
| --- | --- | --- |
| Preserve | Highest scoring move from 0 to 47 | [Preserve designer](protected-starts.md) |
| Inspect Design | Highest scoring move from 0 to 47 | [Inspection designer](one-inspection.md) |
| Inspect Test | Most likely originally passing start for each of 48 edits | Inspection tester |
| Sign Forecast | Pass probability on each of eight signed loads | [Sign forecaster](eight-signs.md) |
| Sign Inspect | Eight weights over where to inspect for a large error | Sign inspector |
| Support Repair | Four probabilities for the four listed repairs | [Support designer](paired-supports.md) |
| Support Load | Four direction probabilities for each of the four repairs | Support challenger |
| Torque Bid | A through H for abstaining or one of seven loads | Sign forecaster |
| Torque Forecast | Eight pass probabilities at the specified torque | Sign forecaster |

Each task uses the three registered seeds after supervision, training against a fixed opponent and self-play. Preserve has a fixed-condition challenger in the second comparison. The sign forecaster has no training on the new torque bids. We use its weights unchanged for both torque questions. Each frozen model gets one entry. In GPT-OSS the only difference between models on the same question is the attention adapter in the last transformer block. Use the original vocabulary rows without mechanical offsets, base subtraction, fitted temperatures or prompt-specific training.

* Take the highest legal logit for an integer choice. Ties go to the first legal option. The inspection mask uses the original grades in the question. Record the unconstrained favorite as well.
* Use softmax with temperature one on the legal options for a probability field. Each binary forecast uses digits 0 and 1. The [grader](../examples/benchmark/events.py) restores physical order and combines repeated views.
* Average probabilities over three seeds. For integers, take a majority at each position. If all seeds disagree, use the first registered seed. Keep every seed’s individual choices.

## Token checks

The [token record](../reports/direct-prompts.json) pins the answer spellings, token IDs, prompt order, marker positions and legality masks. Each tokenizer passed 6,308 distinct position and answer checks across the nine representative prompts, including all 128 candidate start IDs for every edit. The full suffix joins the original tokens exactly on each of the 9,024 prompts. A preliminary spelling with an equals sign merged four bid letters with the marker in GPT-OSS. Ending the bid marker with a newline kept all eight choices separate on both tokenizers.

| Frozen tokenizer | Tokens before padding | Marker positions | Scores per traversal |
| --- | ---: | ---: | ---: |
| GPT-OSS-120B | 3,775,288 | 112,884 | 12,811,616 |
| Inkling-2-Mini-Base | 3,333,748 | 112,884 | 12,811,616 |

Totals here cover one set of responses. GPT-OSS can share its first 35 layers across ten sets of responses. Each Inkling request runs alone without padding. Use the [project environment](../AGENTS.md#checks) and the two pinned checkpoints. With a fresh checkout, use `record` only if you have no existing `reports/direct-prompts.json`.

```sh
export PYTHONPATH=src
python scripts/download_experiments.py event-prompts
python scripts/workshop/direct_prompts.py verify --checkpoints "$CHECKPOINTS"
```

The [encoder](../src/nanollm/workshop/direct_prompts.py) reads the prompt tables and both tokenizers. The [response functions](../src/atompile/direct_events.py) implement the masks and votes. The two encodings reproduced the same receipt when the order of tasks and models was reversed on the Spark.

## Running the comparison

Keep the standard [experiment setup](../AGENTS.md#checks) and the pinned CUDA environment separate. Use one GPU job at a time.

The [Inkling loader](../src/nanollm/workshop/inkling_compact.py) keeps eight of the recurrent layers’ expert weights expanded. The remaining layers share space for one pair of BF16 matrices. Each layer reconstructs the values it needs from the original NVFP4 or MXFP8 checkpoint. Before measuring the new tasks, require both of these checks.

1. Compare every BF16 bit with the installed Transformers converter across all 24 layers. Include both the gate and up projection and the down projection. This covers 24,461,180,928 scalars.
2. Take the first and last question in each event and order from the [earlier practice comparison](machine-practice.md), plus the shortest and longest token sequences. All six previous answer scores must match on all 28 prompts.

The [GPT-OSS inference path](../src/nanollm/workshop/direct_gpt.py) decodes groups of 16 experts once per layer and reuses them across batches. It checks each new set of expert matrices against the original streaming operation on its first input. The prompt and readout batch sizes are four and eight. Keep the last, adapted layer in memory, sharing the other layers’ outputs across all ten players per task. With four bid prompts we duplicate the questions to fill the last batch. Extra rows have no vote.

### Reproduce the predictions

Supply the verified Event Prompts tables at `artifacts/experiments/event-prompts`, the four task adapter archives at their matching paths in `artifacts/experiments` and the pinned base checkpoints under `CHECKPOINTS`. Or point `--models` at the parent of the original three training folders `inspection-players`, `support-players` and `sign-players`, and `--preserve` at the exported `preserve-players`. The [runner](../scripts/workshop/direct_players.py) verifies the individual adapters against the training receipts. A source checkout needs the matching support fit report.

In a new run use fresh output directories. The `record` commands write new reports in `reports/`. Keep previously published copies separately when regenerating them. Use `verify` with existing reports.

```sh
python scripts/workshop/inkling_compact.py record --checkpoints "$CHECKPOINTS"
python scripts/workshop/inkling_compact.py verify --checkpoints "$CHECKPOINTS"
fit=$(python -c 'from atompile.direct_players import FIT, digest; print(digest(FIT))')
proof=$(python -c 'from atompile.direct_players import PROOF, digest; print(digest(PROOF))')

runner=scripts/workshop/direct_players.py
for step in inputs first repeat record verify
do
    python "$runner" gpt-oss "$step" --fit "$fit" --checkpoints "$CHECKPOINTS" --root runs/direct-gpt
done
for step in inputs first repeat record verify
do
    python "$runner" inkling "$step" --proof "$proof" --checkpoints "$CHECKPOINTS" --root runs/direct-inkling
done
```

Use `--count 1` with `first` or `repeat` to finish one more block before stopping. A subsequent run verifies previously recorded blocks against the model, code and token checks. The second traversal reverses the block and player orders. For each block it must reproduce the SHA-256 of the complete float32 score matrix. The per-block timings include the body, projections and transfer of scores. They exclude checkpoint verification, setup, prompt encoding and storage. Both runs use the same Spark.

### What is retained?

The [archive reader](../src/atompile/direct_players.py) recovers individual responses, votes and legal start masks. Inspect Test has 98,304 choices, with 128 possible scores each. It retains the winner and runner-up among the original passes and the unrestricted winner for every move, along with those three scores. You can audit how often the legality check changed an action. Recomputing the full distribution over starts requires the checkpoint. The other eight events keep all their decision logits, including the losing options.

A complete synthetic trial on the Spark checked both traversal orders with the released prompts. It reconstructed all 117,312 GPT-OSS response rows, including votes, and 9,024 Inkling responses. These counts test the archive format. They provide no evidence of model quality.

## Which GPT-OSS decisions changed?

The [GPT-OSS run](../reports/direct-gpt-oss.json) answered all 9,024 prompts, 3,775,288 tokens before padding. Both passes matched on all **380 full score digests**. Each covers one player on one of 38 blocks. Each traversal scored 128,116,160 values across the frozen model and nine adapted players per event. The [protocol](../configs/direct-events.json) reuses the sign forecasters for both torque events. The run used 63 adapters across the nine tasks. The timed blocks took 89.72 and 89.26 minutes on the Spark. The [response archive](../reports/direct-gpt-oss.json.gz) also supports the three ensemble submissions.

On Inspect Test the frozen model’s highest-scoring launch fell outside the legal set on 2,709 of 98,304 proposals. For the three supervised players it happened on 11,966, 12,404 and 12,160. For the three self-play players it happened on 3,050, 5,766 and 5,030. The public action rule limits inspection to starts the original wheel passed. Each submitted choice respects that restriction.

All 13 submissions gave exactly the same direct torque bids, even though their forecast files all differed. On Inspect Design the first supervised seed reproduced its full ensemble’s submission. The [scorer](../examples/benchmark/grade_direct.py) checks each changed decision against the simulation outcomes.

## Compare your model on the same drafts

Use the [event runner](../examples/benchmark/README.md#collect-a-run) to record your model’s answers. The [comparison script](../examples/benchmark/grade_direct.py) reads your local run and calls the task’s original scorer. It sends no data to an inference service.

```sh
grader=examples/benchmark/grade_direct.py
python "$grader" compare runs/my-entry
python "$grader" compare runs/my-entry --player base
python "$grader" compare runs/my-entry --model inkling
python "$grader" answers inspect-design --player supervised > supervised.jsonl
```

The default comparison is the self-play ensemble. In the two launch design tasks, `gained` counts drafts **your model alone wins** and `lost` counts drafts only the reference wins. A missed or invalid move earns no win. The net gain equals your total wins minus the reference wins. The paired test uses only the drafts with different win indicators. Set `--player` to one seed such as `league-2731504` for Inspect Design. On Inkling only `base` is available.

The reader keeps the original submitted float64 probabilities alongside the float32 logits. The two Spark passes must match on both. This lets another computer export the exact same JSON even when its exponential function differs in the last bit. The reader checks probabilities against the softmax within eight times float64 machine epsilon in relative error and verifies the SHA-256 of each reconstructed answer file. The integer votes require exact agreement.

## Compact Inkling verification

The [two Spark checks](../reports/inkling-compact.json) matched every bit of **24,461,180,928 BF16 expert values** against the original converter. They also matched **168 earlier logits**, covering 28 control questions with six choices apiece. Both runs included the same 24 layers. The compact loader leaves 11,083,984,896 bytes of expert codes and scales packed and expands them as needed during a forward pass. The result checks the expert values exhaustively and the end-to-end path on a sample.

Two implementation issues surfaced before those checks passed.

- The upstream loader tried to reserve 49.19 GiB in one optional warmup request by counting the virtual expert arrays at their logical size. We disable this preallocation inside the isolated load call. The allocation cap and host memory reserve still apply.
- The first kernel disagreed on raw bits even though the largest numerical difference was zero. BF16 can store both positive and negative zero. The [kernel](../src/nanollm/workshop/inkling_expand.py) now forms each sign from the codes and scale factors. It rounds the magnitude to nearest with ties to even. This also keeps the CPU interpreter’s result consistent with the GPU.

Run `TRITON_INTERPRET=1 python -m pytest -q tests/test_inkling_compact.py` for the small checks. They cover 8,192 synthetic values including signed zeros, both storage formats and both projection arrangements. They also check that changing only a zero’s sign fails the comparison. A complete run uses the original checkpoint and commands above.

## Compare single answers

[Download Event Results](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-results) for exact submissions and scores. The checked archive manifest SHA-256 is [`a3d3c26a8ab2467fcb92dc1b358cadd0ff0db38176d438c823feef03d99b8362`](https://huggingface.co/datasets/nicktitterton/atompile/blob/4f42bb5f8f283a8e9d73143d6bc46297a8baf545/manifest.json).

[Event Prompts](atombench-data.md#nine-more-tasks) contains just the questions. Event Results holds exact model replies and the original score for each full submission. Keep the two editions separate when testing another model. The [reader](../src/atompile/event_results.py) can compare two launch designers on each draft without running either model or the simulator.

Each event has two frozen checkpoints, nine individual GPT-OSS adapters and three votes over those adapters. A model’s `reply` is a single JSON line, preserving the original IDs and numbers. Join it to a question by event and ID and check `prompt_sha256`. The split name uses underscores where the event ID uses hyphens. The `unit` column groups multiple views or loads on the same example. For paired supports one unit holds two wheels.

The following example needs only the two Inspect Design tables. Run it from an updated checkout.

```sh
python scripts/download_tables.py event-results --table scores inspect_design \
    --table answers inspect_design --limit-mb 20
```

```python
from atompile import event_results as results

db = results.evidence()
print(results.compare(db))  # GPT-OSS self-play compared with the frozen checkpoint
print(results.compare(db, challenger="inkling/base"))
print(results.answers(db).splitlines()[0])  # First self-play vote
```

On Preserve and Inspect Design, read the `before` and `after` masks as hexadecimal integers. A set bit at position *i* means start *i* passed. Compare the two integers to find every start a particular edit lost or recovered. The two-sided test counts drafts where only one player earned a strict win. On Inspect Test, one bit of `caught_mask` per edit records whether the selected start failed after the edit.

The builder checks the [public scorer](../examples/benchmark/grade_direct.py) against the two recorded predictions and the original task outcomes. The table reader can independently reconstruct each response file, verify the three-seed votes, count recovered and lost starts, and recompute the paired win totals. A score on these public practice drafts is descriptive. A new generalization test needs new machines.

## Inkling on the same questions

The [Inkling-2-Mini-Base run](../reports/direct-inkling.json) covered the same 9,024 questions. The frozen model read 3,333,748 tokens before padding and supplied 12,811,616 scores. All 35 full score digests repeated in the opposite traversal. The timed blocks took 169.67 and 157.01 minutes on the Spark. Inkling ran one question at a time. GPT-OSS batched the questions and shared computation across its ten sets of responses, so the total times cannot isolate the effect of checkpoint size.

For 4,526 of the 98,304 Inspect Test proposals, Inkling put the highest score on a start the original wheel failed. As for GPT-OSS, the submitted check is the highest-scoring legal option. The [response archive](../reports/direct-inkling.json.gz) preserves the top two legal choices and the unrestricted favorite for each proposal. The direct score uses the first legal choice.
