# AtomPile Load Feedback

Would you make a different change to the teeth of a gear if you learned which load was causing the most torque error? This release pairs two versions of each request with one set of measurements. The designer can change two nearby teeth, the tester names a load and the better gear stays installed.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/load-feedback.md) · [Read the tables](https://github.com/NTitterton/atompile/blob/main/docs/feedback-tables.md) · [Results](provenance/results.json) · [New adapters](https://huggingface.co/nicktitterton/nanollm/tree/feedback-designers) · [Controls](https://huggingface.co/nicktitterton/nanollm/tree/pair-designers)

**Work in progress.** The extra line increased the self-play designer’s final worst cost by 4.829 (pN nm)² on 960 stationary requests with new offsets, averaged over three seeds. This is 5.82% of the plain model’s incremental improvement or 0.0145% of its final cost. On matched additive proposals, all testers identified the hardest load on 582 of 960 requests. Reusing the incumbent’s hardest load gave 734. The 960 requests share eight displacements and one gear family.

{{COUNTS}}

## Ask the question before opening the measurements

Each `games` row gives the same gear and 49 observations to both versions. `prompt` gives a rounded cost. `informed` adds the indices of the two hardest signed loads on the incumbent and their rounded difference. The observation array follows the physical draft and then all 48 single replacements, grouped by tooth. Read the mounting in milliangstrom and signed torques in pN nm.

Use `rotors`, `edits`, `layouts` and `excluded` to reconstruct the available assemblies and balance constraints. Exact superposition at separated teeth gives 648 further drawings. The incumbent is the word with the lowest worst-load cost among these 697 drawings. Lock your extra trial and tester choice before reading outcomes.

## Score a trial

Actions 0 through 431 select a tooth, another one to three steps ahead and a replacement at each. In `trials` the layout is request then action. Each has a drawing word, its physical index, eight estimates, eight measured costs and missed or clipped angle counts. `checks` includes exceptions for earlier drawings and one digest per request. The integer costs include balance penalties. Divide by 256 million for training and 512 million for test to get mean squared error in (pN nm)². Keep the incumbent unless the trial strictly reduces the highest cost.

`panels` gives a signed test grid over 256 driver angles at each phase and mounting. Read local tooth indices in ascending order. Use their alternative digits as a base-four index into groups of 36 readings. Interpret stop codes before converting to torque. The CPU [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/feedback_tables.py) restores the grid and recomputes the two prompts. `decisions` contains the unmodified base scores and 24 adapted score vectors per prompt. It includes answers. The two training treatments use the same calibration rules.

## Overlap and use

These 1,024 training games also appear in [Pair Trial](https://huggingface.co/datasets/nicktitterton/atompile/tree/pair-trial). Do not count them twice. All 960 test cases have new mountings and new loads. Each displacement is reused at eight registers and each mounting has 15 overlapping bands. The geometry family, starting cuts and training controls are shared. These are public research examples. Hold out new groups for independent tests.

## Source and limits

These are simulations derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The [upstream license](provenance/Diamond_Machine_Parts.LICENSE) and credits travel with the data. We used `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed the tooth cuts and body, added hydrogen at cut bonds and calculated responses. See the [catalog](provenance/catalog.json) and [object list](provenance/objects.csv). The test checks a numerical drawing under a specified contact approximation. It does not establish stability, manufacturing feasibility or the efficiency of a moving gear.
