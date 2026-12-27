# Portable placement policies

Copyright 2026 Nick Titterton. The trained placement policies named `turn-*-geometry-*.safetensors` and disturbance testers named `tester-*.safetensors` use the [Apache License, Version 2.0](../third_party/Apache-2.0.txt). Each of these two families contains three sets of parameters per file. The linear selector `cycle-linear.json` also uses Apache 2.0. These models operate on geometry or short measurements without a language model.

Training uses AtomPile Machines and the associated motion experiments, including designs derived from Tom Moore's Diamond Machine Parts. Retain the [CAD notice](../third_party/Diamond_Machine_Parts.LICENSE). The [training guide](https://github.com/NTitterton/atompile/blob/main/docs/full-turns.md) gives the data, scope, evaluation and limitations.

The two five-way selectors `cycle-joint.safetensors` and `cycle-screen.safetensors` are Apache 2.0 models. The first uses frozen states from [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) with short measurements. The second uses only short measurements. The [five-way study](../docs/robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns) describes the training data and the original proposal model.

Each `turn-*-contact-*.safetensors` file holds three [contact policies](../docs/contact-fields.md) under Apache 2.0. They use the compact `examples/drive/contact-fields.parquet` table of static measurements under CC BY 4.0, subject to the same CAD attribution as the other gear data. No GPT-OSS state is required for these policies.

The compact [motion estimates](../docs/fast-turns.md) in `examples/drive/fast-turns.parquet` and `examples/drive/log-turns.parquet` use CC BY 4.0 for the new measurements. Credit Nick Titterton, 2026, and retain the [Diamond Machine Parts notice](../third_party/Diamond_Machine_Parts.LICENSE) for Tom Moore’s original designs.

The `turn-*-heads.safetensors` files contain compact output adapters for [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b) under Apache 2.0. The [replay data](../docs/full-turns.md#replay-gpt-oss-on-a-cpu) in `examples/drive/turn-states.parquet` and `examples/drive/turn-tokens.json` use CC BY 4.0 for the new work by Nick Titterton, 2026. The underlying OpenAI model uses [Apache 2.0](https://huggingface.co/openai/gpt-oss-120b/blob/main/LICENSE). Retain the CAD notice above for the placement questions.

The six `probe-*.safetensors` files and three `turn-full-fast-*.safetensors` files are Apache 2.0 models trained on the [five-proposal game](../docs/five-probes.md) and [interpolated motions](../docs/fast-turns.md), respectively. The joint search policies use frozen GPT-OSS-120B states. The geometry and interpolation players can run from the bundled mechanical data. Retain Tom Moore's CAD notice for the source designs.

The three `turn-full-fast_gpt-*.safetensors` files contain the [motion and language selectors](../docs/fast-turns.md#try-the-language-and-motion-model) under Apache 2.0. Each bundles three fits using the frozen prompt states of GPT-OSS-120B and estimated motions from AtomPile. Retain the source attributions and licenses above.

The `joint-suggested.safetensors` and `joint-matched.safetensors` files hold the [gear selectors and stress policies](../docs/joint-design.md#reproduce-the-chooser-training), copyright 2026 Nick Titterton, under Apache 2.0. These networks use recorded GPT-OSS-120B observations. The original model, contact data and CAD notices above still apply.
