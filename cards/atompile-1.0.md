# AtomPile 1.0.0

**Start with a question about a machine, then trace it to the atoms and simulation that determined the answer.** The full release includes 36,028,913 atomistic frames, force labels, structured questions, design programs and simulated matches. Its 42.85 GB of files derive from a larger source collection. The GPT-OSS-120B experiments used selected training examples.

[Data guide](https://github.com/NTitterton/atompile/blob/main/docs/data.md) · [Provenance](https://github.com/NTitterton/atompile/blob/main/sources/catalog.json) · [Models](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0) · [AtomBench questions](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-atombench)

## Start small

Install the [nanoLLM 1.0.0 package](https://github.com/NTitterton/atompile) and `huggingface-hub>=1,<3`. Run `atompile release` to see sizes. Use `atompile release --get machines` for the machine edition. The [reader](https://github.com/NTitterton/atompile/blob/main/docs/data.md) can also fetch one table at a time.

The smaller editions overlap this collection. Choose [Machines](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-machines) for mechanisms, [Carbon](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-carbon) for carbon structures, [SFT](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-sft) for worked examples or [Preferences](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-preferences) for paired choices. Pass the full tag as the revision, then choose a configuration and split from that edition. The 1.0.0 tags keep the original v1 tables intact. Additional studies continue on the [research branches](https://github.com/NTitterton/atompile/blob/main/docs/data.md#what-came-after-v1).

New data and annotations are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copyright 2026 Nick Titterton. Preserve the source authors’ credits, [license notice](https://huggingface.co/datasets/nicktitterton/atompile/blob/v1.0.0/LICENSE.md) and [component terms](https://github.com/NTitterton/atompile/blob/main/RELEASE.md#licensing-and-attribution).

## Using the full release
