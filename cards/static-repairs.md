## Follow the two-edit designers

The `repair` split adds **{{TOTAL}} force vectors**. It tests the first 18 transfer installations of the [language model experiment](https://github.com/NTitterton/atompile/blob/main/docs/static-load.md#can-the-language-models-repair-hold-the-load). The two signs use the same load magnitude and shaft errors at 10 Å core radius. Rigid motion and these static checks use different force laws.

In `designs`, a label such as `002/league` refers to session 2, zero-based, using GPT-OSS-120B after self-play. Other entries are `opening` for the original, `base` for pretrained GPT-OSS, `sft` for imitation, `readings` for the 95B control with feedback and `rule` for the fixed edits. Several labels on one row mean those methods selected exactly the same build. Each session has one result for each sign and method. Count a session as holding a load only if it passes in both directions. Join on the split and ID within this release. Use the numeric session and method to find the [underlying two-edit sessions](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs).

[Selected repairs](provenance/repair_selection.json) · [Controls](provenance/controls_selection.json) · [Trial order](provenance/repair_schedule.json) · [Results](provenance/repair_results.json) · [Independent check](provenance/repair_check.json)
