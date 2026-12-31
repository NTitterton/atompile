# Does the answer depend on its letter?

On the 96 [Forecast questions](machine-practice.md#recognizing-a-failure), 72 simulated launches passed and 24 failed. Every GPT-OSS player predicted a failure on every question. A successful launch was always called A. What happens if we let every possible status take that position once?

The [plan](../configs/six-orders.json) asks whether **the base model gets above 50% balanced accuracy** after averaging the six orders. Pass recall and failure recall count equally. The chosen status still has to win against the other five. We also check the six-way accuracy and probability error. These are familiar, public questions.

## Let each option appear once under each letter

Start with the 384 original prompts. Rotate just the six answer rows. In the second prompt, move the A row to the end and relabel the choices A through F. Keep going until each option has been first once. Keep the question, measurements, units and instructions untouched. Where a prompt includes separate results for a draft, keep them in place. For the six events with an existing second presentation, advancing three rows must recover that entire prompt byte for byte.

For a particular design, look up the model score of the letter attached to it in each prompt. Take the mean of those six scores. Choose the design with the highest mean. If two designs tie, use their order in the original prompt and record the tie. A fixed preference for an answer letter adds the same amount to each design’s mean, so it cancels. A preference that depends on neighboring options or on the text can remain.

Use the same rule for the six statuses. For example, the probability assigned to passing is the softmax probability of the first original option after pooling. In a single prompt, use the probability of whichever letter means a pass in that prompt.

## Compare equal questions and disclose the cost

The [original evaluation](machine-practice.md#the-28-players) supplies the base model and three families of nine adapters each. Every player sees each prompt in isolation with a batch size of one. We repeated all six presentations, including the old prompts, and checked every old logit. A second traversal visited the three groups of orders in reverse. We kept the prompts and new scores separate from the answer key until both traversals agreed.

For each event, report the result of pooling and the score for each single order. A separate comparison with the mean of the individual grades asks whether combining six readings helped more than picking an order at random. Check how often the same letter won all six times and how often the same physical option won. Here “same” means the same row in the original list. Two different choices can lead to the same installed machine.

This method takes **six model calls per decision** and no simulator calls. The official practice results stay fixed. This is a study of presentation effects on known cases. It does not test transfer to new machines.

## Which information changes?

The [token check](../reports/six-orders-inputs.json) passed for all 2,304 prompts. Each two-order group uses exactly 241,980 prompt tokens, with at most 380 in any request. Each response letter needs a single token. The complete six-order run uses **725,940 prompt tokens** before sharing computations among the 28 players. The repeated run costs as much again.

## Did changing the order reproduce the original scores?

Yes. Both traversals of the [six presentations](../reports/six-orders-choices.json) produced the same **387,072 raw scores**. The comparison includes all 112,896 previous scores, covering 384 original prompts and the 288 existing half-turns for each of the 28 players. The public record commits to all 28 sets of answers before grading. Each set covers the same 384 questions.

## Did the model recognize both outcomes?

**No. Every player switched from predicting 96 failures to predicting 96 passes.** This happened for the unmodified GPT-OSS-120B and all 27 adapters. The pooled decision got all 72 passing launches right and missed all 24 failures. The base model’s exact six-way accuracy went from 0% to 75%. Its balanced accuracy stayed at **50%**, the same score either constant prediction earns.

| Position of “pass” | Predicted passes | Passes found, of 72 | Failures found, of 24 | Balanced accuracy | Exact status | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, original | 0 | 0 | 24 | 50.00% | 0.00% | 0.6831 |
| F | 96 | 72 | 0 | 50.00% | 75.00% | 0.2498 |
| E | 96 | 72 | 0 | 50.00% | 75.00% | 0.2485 |
| D | 96 | 72 | 0 | 50.00% | 75.00% | 0.2488 |
| C | 66 | 51 | 9 | 54.17% | 53.13% | 0.3089 |
| B | 10 | 6 | 20 | 45.83% | 9.38% | 0.5813 |
| Mean logits, six calls | 96 | 72 | 0 | 50.00% | 75.00% | 0.2356 |

Each row uses the same 96 questions and the base model. A correct failure type counts toward exact status. Any predicted failure on a failed question counts toward failure recall. The Brier score is the mean squared error of the pass probability. For scale, a constant probability of 0.75, the observed pass fraction, has error 0.1875 on this set. The fraction uses the answers and is only a reference.

The base model never picked A on **any** of the 576 Forecast presentations. On Mount it picked A on 284 of 288. This difference matters when trying to correct a letter preference. Even a single model can show very different preferences across tasks.

## Which choices benefited from six calls?

| Base model, same questions | Original | Mean of six separate grades | Grade after pooling | Same letter all six | Same original option all six |
| --- | ---: | ---: | ---: | ---: | ---: |
| Output, optimal fraction | 0.0208 | 0.0556 | 0.0000 | 0 | 0 |
| Light, optimal fraction | 0.3125 | 0.2708 | 0.2917 | 0 | 2 |
| Diameter, optimal fraction | 0.0625 | 0.0833 | 0.0417 | 0 | 17 |
| Forecast, exact status | 0.0000 | 0.4792 | 0.7500 | 0 | 0 |
| Mount, perfect fraction | 0.0833 | 0.0729 | 0.0625 | 44 | 0 |
| Repair, gain | 0.0729 | 0.0653 | 0.0729 | 42 | 0 |
| Exchange, game score | 0.3333 | 0.3529 | 0.1745 | 4 | 0 |

Each event has 48 questions except Forecast, which has 96. Pooling can hurt. On Exchange the base model scored worse after pooling than in **any** of the six individual orders. On Output it missed every optimum. No player needed the pooled tie rule anywhere on this panel.

### Did training change that pattern?

These grades use mean logits within each player. For trained players we then average the grades over the three seeds of the corresponding specialist.

| Event | Base | Supervised | Uniform opponent | Self-play | Self-play less supervised |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mount, Shims | 0.0625 | 0.0694 | 0.0417 | 0.0486 | −0.0208 |
| Repair, Rebuild | 0.0729 | 0.0781 | 0.0677 | 0.0608 | −0.0174 |
| Exchange, Sectors | 0.1745 | 0.5634 | 0.5556 | 0.5690 | +0.0056 |

On Exchange, trained designers benefited from pooling. The three self-play seeds averaged **0.5690**, up from 0.4995 for a random presentation and 0.4878 for the original order. Most of the gap to the base model was already present after supervision. The self-play advantage over supervision was 0.0000, 0.0078 and 0.0091 by seed. The [estimate of net gain](machine-practice.md#what-did-the-models-get-right) still scored better at 0.780.

The [sealed answers](https://github.com/NTitterton/atompile/commit/31c55d6b43cbaae7aa9484a784c7d8258ecc0422) preceded the [complete grades](../reports/six-orders.json). The source, 1.0.0 wheel and standalone AtomBench grader agreed on all 28 submissions on the Spark. The six GPU groups took 12,292 seconds combined across the two traversals. The same hardware ran both. The public questions and existing single-call results remain available separately.

## Follow one option through all six calls

[Open the offline comparison](../examples/benchmark/six-orders.html) from a local checkout, or [save the HTML file](https://raw.githubusercontent.com/NTitterton/atompile/main/examples/benchmark/six-orders.html) and open it in a browser. The file includes outcomes. Complete any [practice questions](../examples/benchmark/README.md#try-it-yourself) first.

The page opens on `forecast.005`, the first failed launch in the published question order. It completed but missed the motion limits. The base model chose “unseated” in the original order. In that call it gave a pass only 3.6% of the probability among the six letters. After pooling the logits it gave a pass **96.1%**. Select a call number to see its exact question and measured result. Switch to **Exchange** to see how often moving a design changes the model’s choice.

**Download player scores** exports every question in all six orders for the selected player. The file goes straight into the `pool` command below. The [builder](../scripts/workshop/order_atlas.py) checks every score against the original results. Run `python scripts/workshop/order_atlas.py` from the root to verify the page and its [receipt](../reports/six-orders-atlas.json). No network or GPU is required.

## Test a model with all six orders

In the current checkout, the [external reader](../examples/benchmark/six_orders.py) works with Python 3.11 or newer and the standard library. Use new output files. The first command writes **2,304** prompts without answers. Only send the `prompt` field to the model, one at a time with fresh context.

```sh
export PYTHONPATH=src
python examples/benchmark/six_orders.py export six.jsonl
```

For each ID return one JSON line with six finite next-token scores in the displayed A to F order. Here is one example of the file format, using illustrative values.

```json
{"id":"output.000.0","logits":[1.2,-0.5,2.1,0.7,0.1,-0.4]}
```

The program rounds each score to float32 before averaging. Use the model's raw letter logits or log probabilities. Keep the scale fixed. Every presentation is required exactly once, in any order. If you can obtain only the winning letter, use the [single-prompt track](atombench.md#run-your-model) instead.

```sh
python examples/benchmark/six_orders.py pool scores.jsonl answers.jsonl
python atombench.pyz score answers.jsonl --strict
```

This writes 384 decisions expressed in the **original order**. The last command uses the [released AtomBench grader](https://github.com/NTitterton/atompile/releases/download/v1.0.0/atombench.pyz). Label submissions as six-call results. Do not count the six copies of the same question as six independent problems.

## Reproduce the model calls

Use the [GPU environment](../AGENTS.md#checks) and the original [Machine Practice designers](machine-practice.md#the-28-players). Set `CK` to the directory of checkpoints. Download the three adapter editions with the command below. Use an empty directory for `RUNS`. The three groups each cover two complete orders. Each process computes the same frozen prefix for all 28 players of a given prompt.

```sh
python scripts/download_experiments.py shim-players rebuild-players sector-players
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUNS=$(mktemp -d)
order_sha() {
  python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
orders() {
  python scripts/workshop/six_orders.py "$@" --checkpoints "$CK"
}
orders validate
plan=$(order_sha reports/six-orders-inputs.json)
for group in 0 1 2
do
  orders predict --plan "$plan" --output "$RUNS" --group "$group" || break
done
for group in 2 1 0
do
  orders predict --plan "$plan" --output "$RUNS" --group "$group" --reverse || break
done
orders verify --plan "$plan" --output "$RUNS"
```

The [input check](../src/nanollm/workshop/six_orders.py) matches the tokenizer, weights and inference code against the original comparison. The [reader](../src/atompile/six_orders.py) checks all the old scores and aligns the options. For a fresh experiment in a checkout without the output files, run `orders inputs` before `orders validate` and use `record` before `verify` with the same arguments.

After verifying the submissions, check the saved decisions and grade them on CPU. Use `grade` before `regrade` to create the result for the first time.

```sh
scores=$(order_sha reports/six-orders-choices.json)
orders check --scores "$scores"
orders regrade --scores "$scores"
```
