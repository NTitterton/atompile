# AtomPile Tooth Launches

**Public practice data, work in progress.** Can an irregular gear start reliably as either shaft accelerates? The search assigned one of four cuts to each of 16 teeth. It screened 6,656 patterns over 128 starts each and progressively refined the estimates. Four proposals and two controls faced the same direct test as ten earlier drawings.

[Reader](https://github.com/NTitterton/atompile/blob/main/docs/tooth-launches.md) · [Selection rules](provenance/rules-motion-search.json) · [Predictions](provenance/motion-proposals.json) · [Measurements](provenance/motion-trials.json)

The designated pattern `2121011122020131` passed **118 of 128** starts against **111** for identical teeth on the same body. It gained eleven starts and lost four. In reverse from rest under torque it passed 11 of 16, up from five. Across 107 shared successes the average of the lower torques went from 886.756 to 883.403 pN nm. Both designs weigh 115,570.736 Da for the moving pair. Selection used evolutionary search on this installation.

{{COUNTS}}

## Find a gain and a loss

```python
from datasets import load_dataset

rows = load_dataset("nicktitterton/atompile", "paired", revision="tooth-launches",
                    split="new", streaming=True)
for r in rows:
    if r["word"] == "2121011122020131" and r["change"]:
        print(r["opening"], r["motor"], r["start"], r["change"])
```

The shared reference uses sixteen repeats of cut zero. Each decision requires a pass at both 5 fs and 1.25 fs. A gain (+1) or loss (−1) compares the exact same launch under the 925 pN nm brake setting. A zero means agreement. The lower of the two successful mean torques is given in pN nm. Failed cases have an empty torque field in `paired`. For the two raw evaluations, including any failure reasons, read `launches` using the same split, word and code. Keep the 128 starts per drawing and related gear families together in any split.

## Read the screening results

The two hexadecimal masks in `masks/search` use one bit per start. The low bit is code zero. Within an opening the code numbers the four starts under speed control and then the same four under constant input torque. These run forward or backward, moving first and then from rest. The separate reserve mask tightens clearance, support force and late speed. The trace digest identifies the full 128 × 16 estimates. Only the nine indexed controls have full scalar estimates here, under `estimates/pilot`. There are 980,992 estimated launches in the search with overlaps across resolutions. Most patterns have no direct evaluation.

The original atom positions in Å are in `rotors/geometry`, with zero-based bonds and local frames. The 16 followers include a comparison drawing outside the four cuts. `plans/settings` stores the configurations, selection and results with their digests. All grades are public. The approximation and direct contacts both assume rigid bodies and cover one service setting. No score here establishes a service life or experimentally verified machine performance.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
