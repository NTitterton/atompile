# nanoLLM 1.0.0 · Placement and atomic structure

**Give it a gear pair and a load. It chooses how to mount the shafts.** This GPT-OSS-120B adapter also ranks bearings and answers multiple-choice questions about atomic structures. The simulator turns predicted fields into a machine and measures what happens. It accepts a constrained menu of actions.

On 960 held-out moving-gear requests, 42 first proposals from the base model passed the initial screen. The supervised model passed 86 and the self-play model passed 175. For stationary gears the base model led 267 to 245. Over [longer motion tests](https://github.com/NTitterton/atompile/blob/main/docs/motion.md#what-survived-a-full-cycle), self-play passed 70 simulations out of 288 versus 69 for supervision. That difference leaves the separate effect of self-play unresolved.

[Try a design](https://github.com/NTitterton/atompile/blob/main/docs/training.md#try-the-placement-model) · [Choose an adapter](https://github.com/NTitterton/atompile/blob/main/docs/training.md#how-the-seven-adapters-fit-together) · [AtomPile](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0) · [AtomBench](https://github.com/NTitterton/atompile/blob/main/docs/atombench.md)

Install the [nanoLLM 1.0.0 package](https://github.com/NTitterton/atompile) and `huggingface-hub>=1,<3`. This adapter has the same weights as the original placement checkpoint. The 1.0.0 tag fixes the card, license and manifest alongside them. Work on new designs continues on the research branches.

## Other tasks

Use one adapter at a time on the pinned base. [Force](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-force) predicts a force direction. [Revision](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-revision) adjusts a mounting. [Assembly](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-assembly) edits the teeth. [Library](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-library) and [Motor](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-motor) select whole programs under different drives. [Commission](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0-commission) tunes a larger transmission.

[Apache 2.0](https://huggingface.co/nicktitterton/nanollm/blob/v1.0.0/LICENSE) covers the new adapter. Copyright 2026 Nick Titterton. The model and components it builds on retain their terms.

## Placement adapter

Rank discrete gear placements and bearing designs under operating constraints, or answer structured questions about atomic neighborhoods and calculated properties. The selected three-digit move maps to a placement in the supplied menu. Science answers use letter tokens.

The adapter requires [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. The package contains only the adapter, examples, metadata, receipts and notices. The model files are in Safetensors format. No custom Hub code is needed to read them.

## Try one proposal

For an offline first run, use the installed package. Its 1.27 MB table covers 11,700 measured settings for one 8-to-16-tooth drive in the training family. Each proposal faces 36 settings. The recorded first choice passes 15. Screening the top five raises this to 16. The best possible count in this 75-choice menu is 18.

```sh
nanollm place first --no-xyz
nanollm place five --budget 5 --compare-all --no-xyz
```

Drop `--no-xyz` with a C11 compiler to export a seated pair. The scores come from short simulated trajectories. To make a fresh prediction with this adapter, first set up the [GPU environment and local GPT-OSS weights](https://github.com/NTitterton/atompile/blob/main/docs/training.md#make-a-fresh-prediction). Run the next commands from the same working directory. The first needs network access. The second runs locally.

```sh
atompile release --get nanollm
nanollm place live --adapter artifacts/snapshots/1.0.0/nanollm --no-xyz
```
