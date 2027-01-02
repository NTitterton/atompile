# AtomPile Tooth Subsets

**Work in progress.** Six changes distinguish the chosen self-play gear from a repeating gear. This release measures every subset of those changes under the same five loads. Three other finalists each have two changes. The four families together cover 69 distinct oriented wheels. [Published study and reading examples](https://github.com/NTitterton/atompile/blob/main/docs/restore-symmetry.md#trace-an-edit-in-atompile) · [Registered comparison](provenance/rules-restore-symmetry.json)

No strict subset of the six edits preserved all 80 starts and at least the same mean credit. Removing the change at site 4 yielded 82 by gaining eight and losing six. None of the 720 ways of adding the six edits kept both credit and pass counts from falling at some point.

{{COUNTS}}

## Work with the tables

- `members/recorded` links 76 subsets to 69 drawings. The low bit of the subset number controls the first modified tooth in increasing site order. Keep the 16 digits of the drawing as a string. A smaller subset qualifies only if it keeps every pass of its finalist and at least as much work credit. The weaker `count_test` allows trading a lost start for another.
- `drawings/recorded` stores the masks, surviving energy sums, trajectory digests and follower geometry hashes. The `short` and `fine` records use 5 and 1.25 fs. Of the 69 drawings, 29 had earlier measurements, including six present in both histories. The two controls were measured again alongside 40 fresh wheels. The two traversals matched.
- `starts/settings` gives the 128 starting conditions. Each of the five 128-bit hexadecimal masks starts at the low bit. Nominal brake torques are 650, 787.5, 925, 1,062.5 and 1,200 pN nm. Each energy triple contains charged supply, work and useful work at uniform speed, in millionths of an eV. It sums the five trajectories for a start which survived all five. Divide joint credit by 256,000,000 for the wheel score. Failures stay in the denominator.
- `edges/recorded` has 204 single additions. The signed credit change uses the same denominator. Weight each by its order count to average over permutations. `orders/recorded` follows all 726 paths and identifies the first setback, if any, starting from move 1.
- `rotors/geometry`, `cuts/geometry` and `plans/settings` provide the reference atoms, bond and edit recipe, and registered sources. The reader can reconstruct all 69 wheels and recompute pass sets and marginal effects from these tables alone.

These are public counterfactuals for selected designs. Keep the reported observations out of any future blind test. A single physical drawing may appear in many paths. This uses rigid bodies and interpolated contact forces at a fixed mounting. It does not establish direct contact dynamics, flexibility, manufacturability or long-term operation.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
