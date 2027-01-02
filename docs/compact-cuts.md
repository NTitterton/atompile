# Can the trained gear designer ignore the order of the list?

Moving a complete option from the front of a list to the back should leave its score alone when it cannot read any other option. In [Separate Cuts](separate-cuts.md#reversing-the-list), moving the options changed **150 of 480** self-play designs. A small numerical difference inside a 36-layer model could alter a close choice.

[Marker Arithmetic](marker-arithmetic.md) tests a different arrangement of the attention calculation on eight practice drawings. Each option gets exactly the question and its own continuation in the same places in memory. This [follow-up protocol](../configs/compact-cuts.json) applies **only if** that first test passes on both the reversal and the eight independent permutations.

## Keep the parameters fixed

Use the same GPT-OSS-120B base model, the same 18 adapters and all four earlier views of the same 480 gear drawings. These adapters learned under the original arrangement. Use the compact calculation in every layer, including the final layer containing the adapter. Use the frozen base with that same calculation for the reference scores. Do not modify the prompts, move an option before inference or retrain the model.

Each drawing contains sixteen possible cuts, paired with sixteen possible openings for a second player to inspect. Use the two digits scored at each position.

| View | What changes |
| --- | --- |
| Standard | The cuts and openings appear in numeric order. |
| Shuffled | Each drawing has its own order of cuts and its own order of openings. |
| Reversed | Reverse all sixteen complete options in the shuffled list. Each cut keeps its opening. |
| Mirrored | Reverse only the cuts. A cut is now paired with a different opening. |

## Which differences matter?

Match the complete options in the shuffled and reversed views **after** reading their scores. The primary test requires bitwise equality for all 291,840 pairs of digit scores across the frozen model and the 18 adapters. Save every score in all four views. Repeat in another process on the same Spark, reversing the groups, final batches and player order.

Keep the original rule of choosing the first maximum after rounding probabilities. An exact tie can still change the answer. Count those changes separately. The mirrored view changes the text inside each option. A change there tests sensitivity to the other player's input.

## Does a more consistent choice help the machine?

Publish the decisions first. Then score them with the [existing 20 fs simulations](shuffled-cuts.md) of all sixteen choices per question. Compare the self-play designer with its earlier masked version on the shuffled view, pairing work differences by drawing with the same 20,000 resamples within site pairs as Separate Cuts. Keep the fixed opponent, supervision and local rule visible.

The physical comparisons describe what happens to existing choices when we change the calculation during inference. These drawings have already been studied. This test does not estimate performance on new gears or resolve the [sensitivity to integration step](marker-refinement.md).

## Reproduce the inference comparison

The [choice reader](../src/atompile/compact_choices.py) checks the [arithmetic result](marker-arithmetic.md) against its recorded layer trace and the version of the compact calculation. It refuses an unsuccessful probe. The [GPU runner](../src/nanollm/workshop/compact_choices.py) opens the original adapters read-only. Before applying the final layer it computes one extra fingerprint after restoring the complete options to the shuffled order. The model itself receives the supplied order.

Follow the [Separate Cuts setup](separate-cuts.md#train-from-the-same-examples) to recover the checkpoint and original player directory. Set `CHECKPOINTS` to the parent of the GPT-OSS checkpoint, `PLAYERS` to that training run’s `players` directory and `NEW` to an unused output directory. Use `record` once before `verify` for a new recording with unused report paths.

```sh
export PYTHONPATH=src
tool=scripts/workshop/compact_choices.py
probe=$(sha256sum reports/marker-arithmetic.json | cut -d' ' -f1)
fit=$(sha256sum reports/separate-fit.json | cut -d' ' -f1)
for phase in preflight predict repeat verify
do
    python "$tool" "$phase" --arithmetic "$probe" --fit "$fit" \
        --checkpoints "$CHECKPOINTS" --models "$PLAYERS" --output "$NEW" || exit 1
done
```

Once recorded, the compact decisions can be verified on a CPU with the checkout and its training dependencies. Both digests of the frozen features and the 1,167,360 raw digit scores must agree between traversals. The raw bytes use little-endian float32. For example, changing only the sign of an exact zero counts as a bit change even though subtracting the two gives zero.

```sh
answers=$(sha256sum reports/compact-choices.json | cut -d' ' -f1)
python scripts/workshop/compact_choices.py check --sha256 "$answers"
```

## Recount the existing launches

The [physical comparison](../src/atompile/compact_scores.py) reconstructs the complete Separate Cuts score report, including its per-question differences from the ordinary designer. It requires the new and earlier decisions to use the same prompts, weights and games. The compact minus masked difference for each question must also equal the difference of their separate comparisons against the ordinary designer.

With the published records, use `verify`. A new design ledger needs `record` first with an unused result path.

```sh
answers=$(sha256sum reports/compact-choices.json | cut -d' ' -f1)
python scripts/workshop/compact_scores.py verify --picks "$answers"
```
