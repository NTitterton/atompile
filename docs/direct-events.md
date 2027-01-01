# Can the trained players answer the public questions?

A person can download the [AtomBench questions](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-prompts), give them to a model and send the answers to a [public scorer](../examples/benchmark/README.md#run-the-nine-additional-tasks). Our original players see their own encodings. Several also start with a mechanical estimate and learn how to correct it. How much of what they learned survives when we take away those extra steps?

The [registered comparison](../configs/direct-events.json) puts frozen GPT-OSS-120B, that same checkpoint with 63 task adapters, and the frozen Inkling-2-Mini-Base model on the same nine tasks. This is a **public practice comparison**. The questions have already been released. Some outcomes were known before the protocol was written. Keep these drafts out of a fresh test of generalization.

## Which result matters most?

In [Inspect Design](one-inspection.md) each player sees an original gear and 128 launch grades. It chooses one of 48 edits to a single tooth. **A win requires a new pass and no lost passes.** On the same 2,048 drafts, how many more wins does the three-seed self-play vote get than the original GPT-OSS model? Report wins gained and lost on the same drafts, the net change and an exact two-sided sign test on the differing win indicators.

The other eight events address different questions. Report each in its original units. Count 80 pairs for the support questions and 196 wheels for the signed load questions. The four rotations used by each of those tasks provide four views of one answer. Direct torque bids and bids computed from probabilities share four wheels. Treat a win on either as a result on those wheels only.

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

The [encoder](../src/nanollm/workshop/direct_prompts.py) reads the prompt tables and both tokenizers. The [response functions](../src/atompile/direct_events.py) implement the masks and votes. The two encodings reproduced the same receipt when the order of tasks and models was reversed on the Spark. Predictions are pending.
