# Does the answer depend on its letter?

On the 96 [Forecast questions](machine-practice.md#recognizing-a-failure), 72 simulated launches passed and 24 failed. Every GPT-OSS player predicted a failure on every question. A successful launch was always called A. What happens if we let every possible status take that position once?

The [plan](../configs/six-orders.json) asks whether **the base model gets above 50% balanced accuracy** after averaging the six orders. Pass recall and failure recall count equally. The chosen status still has to win against the other five. We also check the six-way accuracy and probability error. These are familiar, public questions.

## Let each option appear once under each letter

Start with the 384 original prompts. Rotate just the six answer rows. In the second prompt, move the A row to the end and relabel the choices A through F. Keep going until each option has been first once. Keep the question, measurements, units and instructions untouched. Where a prompt includes separate results for a draft, keep them in place. For the six events with an existing second presentation, advancing three rows must recover that entire prompt byte for byte.

For a particular design, look up the model score of the letter attached to it in each prompt. Take the mean of those six scores. Choose the design with the highest mean. If two designs tie, use their order in the original prompt and record the tie. A fixed preference for an answer letter adds the same amount to each design’s mean, so it cancels. A preference that depends on neighboring options or on the text can remain.

Use the same rule for the six statuses. For example, the probability assigned to passing is the softmax probability of the first original option after pooling. In a single prompt, use the probability of whichever letter means a pass in that prompt.

## Compare equal questions and disclose the cost

The [original evaluation](machine-practice.md#the-28-players) supplies the base model and three families of nine adapters each. Every player sees each prompt in isolation with a batch size of one. We will repeat all six presentations, including the old prompts, and check every old logit. A second traversal visits the three groups of orders in reverse. Keep the prompts and scores separate from the answer key until both traversals agree.

For each event, report the result of pooling and the score for each single order. A separate comparison with the mean of the individual grades asks whether combining six readings helped more than picking an order at random. Check how often the same letter won all six times and how often the same physical option won. Here “same” means the same row in the original list. Two different choices can lead to the same installed machine.

This method takes **six model calls per decision** and no simulator calls. The official practice results stay fixed. This is a study of presentation effects on known cases. It does not test transfer to new machines.

## Which information changes?

The [token check](../reports/six-orders-inputs.json) passed for all 2,304 prompts. Each two-order group uses exactly 241,980 prompt tokens, with at most 380 in any request. Each response letter needs a single token. The complete six-order run uses **725,940 prompt tokens** before sharing computations among the 28 players. The repeated run costs as much again.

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
