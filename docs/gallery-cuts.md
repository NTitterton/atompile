# Take weight out of Move 42

Which matters more, how much carbon you remove or where you remove it? Open [cuts.html](../site/cuts.html) in a local checkout or [build a portable copy](../site/README.md#build-a-portable-copy). The current page pairs **all 207 balanced wheels** with [eight signed tests each](all-cuts.md). The [December 31 download](https://github.com/NTitterton/atompile/releases/download/gallery-cuts-20261231/gallery.zip) contains just the first 11 measurements. Both start with the [four-cut choice](four-cuts.md#which-cuts-did-the-models-make) of the GPT-OSS-120B self-play designers. All results are simulations.

## Try two comparisons

1. Choose **3** under **Number of cuts**. These three paths remove 24 carbons. Together with the input gear the machine weighs **122,000.167 Da**. Change back to **4**. It still loses 24 carbons, but two fewer hydrogens remain. It comes in **1.849 Da below budget**. The four-cut wheel has a different set of holes.
2. Keep four cuts. Change **GPT-OSS · self-play** to **Spring search**. The pair mass stays at **121,998.151 Da**. Use **Compare loads** to see what changed on each diameter and in each direction. The search uses the parent’s measured twist and the new spring stiffness. The model scores each chain on its own. The [nominations](../reports/four-cuts-choices.json) were fixed before measuring the new wheels.

The measurements reversed the spring estimate on this comparison. Self-play had the lower measured peak, **40.306 millidegrees** against **40.593**. Both passed six loads and returned after all eight. None of the 11 nominated shapes [passed all eight](four-cuts.md#did-any-nominated-wheel-qualify). For the nominated single cut, chain 15, the force solver left one load unresolved. We report it as unsolved and show a dash for its twist. A stopped trial on another wheel has no release.

## Try your own cuts

A number points to the mean position of one of 20 carbon paths before removal. The numbers are zero-based. Choose a blue number to restore a path, or **Restore all** to start with Move 42. Choose a solid outline to cut. A dashed outline means the path is unavailable with the current selection. Paths can share atoms, touch, or leave no way to reach any of the four registered mass groups. In some combinations a partial cut is only a proposal. The mass then assumes the same cap rule and the wheel still shows the original atoms. To return to a model’s choice, use one of the numbered cut counts.

**A cut, up close** shows the original carbons of a selected path in blue, together with their immediate neighbors. This view uses a separate camera for each path. The page samples 128 viewing directions, picks the one that best separates those sites in projection and turns the longest projected span horizontal. Each cap on a newly exposed bond is hydrogen. **Show original** switches between the original cut sites and the new caps on the edited wheel. **Rotate in 3D** gives access to the far side. Choose **Choose cuts** to return to the plan. The scale is calibrated in the plane of the screen.

Each of the **453** listed combinations is a physical choice of one to four non-touching paths of the required sizes. The screen rejected **246** on balance. The shift is the change in the center of mass in the shaft-normal plane relative to the full H16 follower. A limit of 0.05 Å applies even when the final mass is below budget. A rejected wheel has no load estimate or export.

## Find the wheel that passed

Select **Browse all 207 wheels** and try three comparisons.

1. **Load the 8/8 wheel** or open [chain 2](../site/cuts.html#cuts-2). On the positive 2–6 load the spring estimate was **40.447508 millidegrees**. The measured twist was **39.978935**. All eight tests passed, with just 0.021065 millidegrees to spare on that load. This wheel still weighs 196.375 Da over the 122,000 Da budget.
2. Choose **4 cuts** and **Most passes**. Select the tallest bar to see the most frequent score. Select **All scores**, switch to a ranking and choose **Load wheel**. Each rank refers to the full group at that mass even when a filter is active. All 83 balanced wheels under budget missed both signs on 2–6.
3. Try [chains 3, 13 and 15](../site/cuts.html#cuts-3-13-15). The unloaded reference never converged. A dash in the measurements means the angle was unavailable. The attempt gets no credit. A valid angle can also lose credit if the wheel fails to return after release.

**Save all tests** exports 1,656 rows regardless of filters. One row represents one sign on one diameter of one drawing. The `panel` column distinguishes the 11 original nominations from 196 fresh wheels. Read `sign` as text to keep leading zeros. `status_zero` and `status_load` explain missing readings. For an invalid state the twist and actual torque are blank. The four `rank_` columns give the original orders at that mass. The carbon hash identifies the deleted H16 sites.

Passing applies to the static test at 1,070 pN nm. Starting, turning, friction and lifetime need separate tests.

## Save a drawing

Select **Save drawing** for a JSON file of the edited pair. The selection also appears at the end of the local page address, for example `#cuts-9-10-15-19`. Comparing with the original or rotating the camera leaves the file unchanged. Use **Restore all** to export the original pair.

* Each rotor has its own atomic numbers, positions in Å and zero-based bond pairs. The common [gallery pose](../site/README.md#what-is-in-a-download) is for comparing drawings. It is neither an energy minimum nor a measured release state.
* `paths` and `removed_h16` locate the extra cuts on top of Move 42. `mass_mDa` is the total pair mass in millidaltons. `forecast_mdeg` stores spring estimates. `static` contains the signed measurements. `measurement` carries the drawing ID, panel and ranks for a cut, or null for Move 42. `nominated_by` is empty for any design outside the 11 nominations, including the original control.
* The SHA-256 fingerprint of a follower covers three consecutive arrays in row order with no headers. Encode the atomic numbers as unsigned bytes, the Cartesian coordinates as little-endian binary64 and the bond indices as little-endian unsigned 16-bit integers. The [browser check](../scripts/check_cut_gallery.py) gives a standard-library implementation in `drawing`.
* The design is derived from Tom Moore’s Diamond Machine Parts. Keep the MIT notice in `cad_notice` and credit the new data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Rebuild and check

Use the project [environment](../AGENTS.md#checks) with the original [gallery inputs](../site/README.md#rebuild-the-drawings). The measurements, nominations and machine arrays must match the [receipt](../reports/gallery-cuts.json). Run these commands from the project root.

```sh
python scripts/workshop/gallery_cuts.py --result 467247d0fab2779095a635b64e25e5b7790c8af34e4163d93c2cd47a2e5cb918 --verify
python scripts/workshop/gallery_cut_results.py --verify
python -m pytest -q tests/test_gallery_cuts.py tests/test_gallery_cut_results.py tests/test_build_gallery.py
```

Drop `--verify` to create missing files in a fresh build. The [builder](../scripts/workshop/gallery_cuts.py) keeps the original binary64 positions and original bond order for surviving atoms. It stores dropped indices, the exact new hydrogen positions and bond endpoints. It independently rebuilds each shape and compares every resulting fingerprint. The embedded data includes no force code or model weights.

With Playwright and Chromium installed, run `python scripts/check_cut_gallery.py`. It extracts a fresh build, blocks remote requests and tests all 453 choices using WebGL and the software renderer. It checks all 207 fingerprints from the exported JSON and compares all 1,656 CSV rows against the signed measurements and predeclared ranks. The [second builder](../scripts/workshop/gallery_cut_results.py) checks the original 11 measurements before writing the [additional results](../reports/gallery-cut-results.json) separately.
