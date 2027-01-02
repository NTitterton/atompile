# Score your own complete wheels

[Eight Moves](eight-moves.md) gives you eight rounds to design the rim of a 16-tooth gear. You can now submit a path for each of the 120 starting wheels and compare the result against the original designers. First [produce eight answer files](../examples/benchmark/README.md#submit-all-120-drawings-together). The answers can come from your model, an engineering rule or a person.

## Record the choices

From the root of the checkout, use the project Python environment. The [scoring tool](../scripts/workshop/score_rims.py) reads data only. Do not send it executable code. The folder you specify must be new. Nothing is uploaded.

```sh
export PYTHONPATH=src
script=scripts/workshop/score_rims.py
run=runs/my-rims
python "$script" submit --root "$run" --files \
    answers-1.jsonl answers-2.jsonl answers-3.jsonl answers-4.jsonl \
    answers-5.jsonl answers-6.jsonl answers-7.jsonl answers-8.jsonl
```

Use `--simultaneous` on `submit` if your policy saw the original wheel at every turn. The [reader](../src/atompile/submitted_rims.py) reconstructs each question in sequence and checks its ID against the submitted answer. Each turn must cover its 120 questions exactly once. The final receipt contains all 960 choices, the starting wheels and all intermediate wheels. Save the SHA-256 it prints as `ENTRY`. Share this digest before grading if comparing models. It commits to the answers and mode. It cannot prove which model produced them or which information was available to it.

## Estimate the cost first

Use `REFERENCE` for the SHA-256 of `reports/eight-fields.json` from the public study. The submission step can run before this archive is available. The later steps need the reference and the launch records it identifies.

```sh
python "$script" plan --root "$run" --entry "$ENTRY" --reference "$REFERENCE"
```

* **Known** wheels match all 16 oriented teeth in the original evaluation. The tool reuses those exact measurements. A rotation can face a different starting contact.
* **Invalid** wheels fail the original center-of-mass restriction. They contribute zero to the mean and stay in the denominator.
* **New** wheels require simulations. Each distinct eligible wheel costs 128 starts × five brakes × two step limits, or 1,280 launches per traversal. If any wheel needs measurement the repeating control adds another 1,280 per traversal. For 120 new wheels the upper bound is 154,880 launches each way.

## Run and replay

If the queue is empty, go directly to `record`. Otherwise use the [native build](../AGENTS.md#checks) and [fine contact fields](indexed-motion.md#rebuild-the-fields). Set `FIELDS` to the directory containing the indexed force grids.

```sh
for phase in measure repeat
do
    python "$script" "$phase" --root "$run" --entry "$ENTRY" --reference "$REFERENCE" \
        --fields "$FIELDS" --workers 2 || exit 1
done
```

The simulation phases can pause after a fixed number of new drawings with `--limit`. Restart the same phase against the same directory. Give both traversals time to finish. They must agree on all launch masks, charged energies and trajectory digests. The control must also agree with the existing archive.

```sh
for phase in record verify
do
    python "$script" "$phase" --root "$run" --entry "$ENTRY" --reference "$REFERENCE" || exit 1
done
```

To share a graded run keep `entry.json`, `measurements.json.gz` and `results.json` together. Give readers your source revision, the identity of the player, the simulation budget and the digest of `results.json`. Use this digest for `RESULT`. The following command checks the scores against the shared measurements and the public comparison set without either traversal folder.

```sh
python "$script" check --root "$run" --entry "$ENTRY" --reference "$REFERENCE" --sha256 "$RESULT"
```

## Read a comparison

`summary.score` averages work credit over every start and drawing. Each credited start must pass all ten trials covering both 5 and 1.25 fs. The per-wheel section `questions` keeps the exact 128-bit pass masks. Repeated wheels count every time a designer proposed them.

Each row under `comparisons` gives your score minus one reference, then the paired interval and wins, ties and losses across starting wheels. Compare with `initial` to see how much you improved the wheels, with `constant` to compare with the repeating gear, and with `local` and `league` to compare with the local rule and the self-play ensemble. The terms under `starts` separate changes in coverage and work at shared starts. The nomination selects the wheel with the most robust starts, then highest score, then lowest drawing code.

These are estimates for a single gear family with rigid atoms and interpolated contacts. The tool cannot establish performance at another mounting. Anyone can reuse these public drawings and inspect the answers. Record simulator access and repeated attempts separately from a blind first proposal.
