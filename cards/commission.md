---
base_model: {{BASE}}
base_model_relation: adapter
library_name: peft
language:
- en
tags:
- lora
- gpt-oss
- materials-science
- reinforcement-learning
---

# nanoLLM · S16–S32 motor adjustment

Given eight pitch periods of measurements on a steady motor, choose a correction to the mount and follower. This specialist starts from the selected nanoLLM placement policy. It uses [{{BASE}}](https://huggingface.co/{{BASE}}/tree/{{REV}}) at revision `{{REV}}`. This private candidate contains LoRA updates, an example and evaluation records. Use this adapter by itself on the specified base.

**Use this adapter to study failed adjustments.** On the held-out three-turn test the original installation passed 52 of 64 cases. The validation-selected adapter passed 41 and the best self-play checkpoint passed 40. For this drive, keeping the original `111` setting was the stronger measured choice. The example below illustrates a successful adjustment.

The input describes a 16-tooth driver and 32-tooth follower. The three digits form one token. Count from zero along each row.

| Position | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Spacing | −0.4 Å | No change | +0.4 Å |
| Axial shift | −1.5 Å | No change | +1.5 Å |
| Follower | Stock | Relieved | Unavailable |

Keep the driver relieved. To reproduce the [example](example.json), feed `input_ids` to the model, take the next-token logits at the last prompt position and select the maximum over `allowed_token_ids[0]`. The corresponding string is in `menus[0]`. The native reader chose `{{NATIVE}}`, PEFT chose `{{PEFT}}` and the sealed evaluation used `{{SEALED}}`. See the [reader comparison](forward.json). Other prompts may have closer ties. With the nanoLLM checkout, compiled contact kernels and source CAD, run

```sh
nanollm commission examples/commission/motor.json artifacts/my-adjustment \
  --adapter artifacts/snapshots/v1/nanollm-commission
```

## Selection and limitations

The [plan](training/commission.json) fixes a menu of 18 adjustments. Adapt the last four attention blocks and output projection on 128 training installations, followed by 12,288 self-play matches over 96 additional windows. Training and validation use one nominal revolution. Choose the earliest highest-utility epoch on 32 validation installations. The [training log](training/fit.json) selected `{{SELECTED}}`. The [test decisions](training/sealed.json) precede measurement of three nominal revolutions on 64 further installations. The credit column is mean useful work divided by ideal work, capped at one and zero on failure.

| Warm start | Passes out of 64 | Credit |
| --- | ---: | ---: |
{{TABLE}}

The primary credit difference against unchanged `111` was {{DELTA}} with paired 95% interval {{INTERVAL}}. See [all comparisons](test.json), including the expectation after shuffling decisions, half-step repeats and starting from rest. Confidence intervals resample installations within signed load. They exclude training-seed variation.

The earlier failures on this same rotor pair motivated the study. These results concern new mounting errors and loads on known parts. They cannot establish performance on unseen topologies. Rigid rotors, viscous load and an approximate contact model omit flexibility, wear, manufacturing limits and much of the thermal environment. The proposed geometries have no experimental validation.

Review the parent [license](provenance/base/LICENSE), [usage policy](provenance/base/USAGE_POLICY) and [Diamond Machine Parts notice](provenance/Diamond_Machine_Parts.LICENSE). No upstream weights or CAD files are included.
