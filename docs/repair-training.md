# Training GPT-OSS-120B to repair a failed transmission

A designer should be able to **see a failure, change the machine and try again**. [Earlier adapters](training.md) generally answered each prompt with one move ID. Here GPT-OSS writes [six consecutive tokens](repairs.md#six-numbers-for-a-repair). Together they name the first failed check, both tooth cuts and the three changes to the mounting. After a real turn in the simulator we can return the measurements and request another edit.

This is an experiment in progress. The [training plan](../configs/repair-training.json) specifies the split, update budget, simulator and primary comparison. The public [v1 adapters](https://huggingface.co/nicktitterton/nanollm) remain a separate release.

## Where the labels come from

The [continuous stress experiment](rivals.md) preserves the parent, the opponent's installation, four launches per machine, four attempted edits and the winner of each round. Turn each such decision into one example. Recreate the Gaussian shifts in the measurement receipts and check the actual installed geometry. Teach the discrete command before its random shift. A winning parent supplies a hold command. Diagnosis uses just the parent, before any repairs.

| Use | Trajectory seeds | Decisions |
| --- | --- | ---: |
| Fit | 121376 and 584492 | 2,304 |
| Select the supervised epoch | 725903 | 1,152 |
| Evaluate new two-step sessions | First 16 full cycles of the [separate repairs plan](../configs/repairs.json) | 96 sessions per model |

Keep all four strategies and all six lineages within each source seed in the same split. Several strategies share stresses and sometimes the same parent. These examples have dependencies, including common initial designs. A trajectory split tests new repairs in the same family. The 95B comparison provides controls only. No model answers from that comparison enter training.

## What the model can change

Run the pinned [GPT-OSS-120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) with its native MXFP4 experts. Train rank-32 LoRA on the query, key, value and output projections in the final block and rank-64 LoRA on the rows for 000 through 060 in the output matrix. Together this gives **851,776 trainable parameters**. The input embedding and all 36 original layers retain their weights. Every legal number is a single vocabulary token. Each field is conditioned on all previous fields.

[The final block](../src/nanollm/workshop/head.py) computes keys and values for the entire prompt. Only the six answer positions need queries, because later operations in that block apply independently to each token. The first prediction uses the last prompt position. The last uses the fifth answer token. Update attention through the expert calculation, preserving the router and the learned attention sinks.

The [memory-bounded loader](../src/nanollm/workshop/blocks.py) stages the frozen prefix one block at a time, expands 16 of the 128 experts at once and recomputes expert products during backpropagation. The [incremental path](../src/nanollm/workshop/stream.py) stores keys and values before repeating attention heads and inserts the new token at the actual prompt length. A per-process allocator limit applies to Torch. The host also needs memory for CUDA, Python, data and the file cache.

## What would count as progress?

1. Fit by conditional cross entropy, then choose the best of five supervised epochs on the validation seed.
2. Starting with that adapter, give an opposing neural policy 32 fresh installations per machine. It predicts which one will be hard. Run a full output turn from rest and at speed in both directions. Sample four independent six-token repairs given those readings. Test all four on that same installation, update both policies, promote the best of the five machines and repeat. The budget is 24 rounds × 12 lineages × 5 machines × 4 launches, **5,760 launches**. There is no continuous mutation noise in this stage.
3. Fix the last trained adapter. Compare untouched GPT-OSS, imitation and live self-play with two greedy edits each. Commit to one machine after each session. Use the same selection and transfer rules as [the local inference comparison](repairs.md#decisions-made-before-testing). The primary estimate is the paired improvement over imitation under fresh mounting, diameter and starting tooth errors. Check the simple controls even if that difference is positive.

The question concerns one rigid gear pair. A valid six-token reply demonstrates adherence to a grammar. Whether it repairs a machine requires independent motion tests. Better scores could reflect more successful launches even if efficiency on the launches both machines complete is unchanged.
