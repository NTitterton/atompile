---
language:
- en
datasets:
- nicktitterton/atompile
tags:
- reinforcement-learning
- materials-science
- pytorch
- safetensors
---
# Rivals · Gear repair policies

Two small neural networks use physical measurements to edit a rigid hydrocarbon transmission and choose difficult installations. The designer sees the current machine and four launches. The tester sees the machine and 32 offered installations. Use this branch on CPU with the [Rivals environment](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md).

## How well did the selected machines run?

In the [held-out comparison](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md#did-learning-the-tester-help), three designers trained against learned testers selected fixed machines that passed 2,126 of 2,304 launches. Training the same way against uniform random tests gave 1,974 passes. All six selected the same tooth cuts and differed in mounting. The learned testers improved reliability in this simulation. On shared passes the machines delivered 68.93% versus 69.32% of total supply. The study evaluates each run's validation winner after 48 rounds of repairs. It does not test a single greedy action on a new machine.

## Try a repair

Use a checkout of [nanoLLM](https://github.com/NTitterton/atompile) with the training and Hub extras. Run from the checkout root with Python imports enabled and the contact kernels built. The downloader checks the exact archived weights against a trusted manifest. The public branch has the same learned arrays with updated licensing and usage information.

```sh
sh scripts/build-contacts.sh
python scripts/download_experiments.py rival-policies
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PIN=$(python -c 'import json; print(json.load(open("reports/experiments.json"))["snapshots"]["rival-policies"]["sha256"])')
python scripts/rival/demo.py --sha256 "$PIN" --opening 0 --trial 761593 --prompt
```

The demonstration selects the tester's most probable challenge, runs four launches, proposes the most likely edit on each axis and tests it. The diagnosis in the displayed code comes from the observed measurements. Use `--uniform` to take the first random installation and `--arm direct` or `--arm frozen` to compare learners. Greedy proposals in this example differ from the random sampling and continuous offsets in training. The study's test panels assess fixed, previously selected builds without further online edits.

## Keep the load and speed fixed

To choose a mounting challenge for a machine of your own, use a [repair request](https://github.com/NTitterton/atompile/blob/main/examples/briefs/repair.json) and all three learned testers. They see the same machine. The [script](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md#stress-a-transmission-at-a-fixed-duty) replaces only the installation errors, interaction diameter multiplier and starting tooth. Run a simulation to check whether their choice is actually harder.

```sh
python scripts/rival/challenge.py runs/menu --sha256 "$PIN" --request examples/briefs/repair.json
nanollm repair runs/selected --request runs/menu/selected.json --refine
nanollm repair runs/uniform --request runs/menu/uniform.json --refine
```

Use `runs/menu/menu.json` to inspect the scores and choices. The uniform control is the first draw from the same 32 offers.

## What is in the file?

[policies.safetensors](policies.safetensors) contains CPU float64 parameters for three seeds. The actor has 13,368 parameters. It uses geometric descriptors of the 44 available cuts per rotor, a 42-value encoding of the parent and four 22-value measurement vectors. A shared network produces probabilities over cuts and three mounting increments. The tester has 1,256 parameters. It combines the parent with seven features per offered installation. [architecture.json](architecture.json) lists parameter groups and valid digit codes.

For each seed, `supervised` is the starting state, including a randomly initialized tester. `frozen` keeps the teacher's design policy throughout search. `direct` updates the designer against uniform offers. `league` updates both networks. Local mutation needs no weights. None of these small networks requires a language model. [Source and loader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/rival/checkpoint.py) · [AtomPile records](https://huggingface.co/datasets/nicktitterton/atompile/tree/rivals) · [Training plan](settings.json) · [Selected machines](selection.json) · [Results](results.json)

All tests concern a single family of rigid S8–H16 gear pairs under a prescribed drive. These policies can exploit the simulator and can propose collisions. A passing trajectory is insufficient evidence for stability, lifetime or manufacturability.
