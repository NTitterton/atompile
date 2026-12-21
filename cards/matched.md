# AtomPile Matched Science

Three diagnostic tasks drawn from a [fixed AtomPile snapshot](#origin). The pairs and groups are designed to measure the value of coordinates and distances when a simpler cue always gives exactly the same recommendation across several questions.

{{COUNTS}}

## How to use the data

- Pass only `matched_questions` to the player. The `id` hashes the message text. Each `prompt` contains one user message and `choices` contains the allowed letters. Answer each prompt independently.
- Join `matched_keys` by ID for scoring. `answer` is the correct letter. `block` links the related questions. `parent_id` and `parent_row` identify the original prompt in `tasks_aligned` in this split. Row numbers start at zero in the order of the parent snapshot reader. The source, object and original row identify the calculation. The JSON in `details` includes privileged measurement data. Withhold the whole key from the player.
- `supervised` contains paired user prompts and assistant completions for training only. It is another representation of the training questions. Use only training rows for fitting. Select on validation. Keep test answers hidden and keep entire blocks together.
- Scores should include each task separately. Report the mean of the three task accuracies if using a single number. Clusters of nearby structures can be correlated. Questions and block counts are not counts of independent materials.

## How the questions match

**Masked atom.** Within each group of four, every printed neighbor symbol is identical in order. All four questions have the same answer menu. Each element wins exactly once. The coordinates differ. Rebuilding the menu can change the correct letter while preserving the correct element.

**Force.** Within each group of six, the central element, method text and ordered neighbor symbols agree. The signed axis pointing away from the first printed neighbor is also identical. The largest signed component of the calculated force takes each possible value once. The local environment is truncated, so the label may depend on atoms outside the visible neighborhood. The parent uses the aligned ANI-2x reference forces.

**Charge.** Within each pair, the two sites have the same central element. Both questions have the same method text, centers and ordered neighbor symbols on each side. The printed distances vary. In one question A has the more positive Löwdin charge. In the other B does. Both Löwdin and Mulliken analysis have to agree on the ordering and differ by at least 0.06 e between sites.

Any rule using only the matched fields has the same accuracy as a uniform answer on the complete blocks, by construction. Selection uses the targets to form these blocks. The resulting distribution differs deliberately from the parent, favors common symbol sequences and excludes many tasks and materials. These diagnostic accuracies do not represent the frequency of success on a random physical frame.

## Origin

The manifest SHA-256 of the parent is `{{PARENT}}`. See `provenance/selection.json` for exclusions, counts and the matching procedure. Questions keep the original composition partition. This supplement excludes source rows used in the v1 science and local-force examples. It can overlap other AtomPile tables and the broader question pool. Avoid fitting another model on parent validation or test rows. Neither these splits nor the matching design control exposure during external pretraining.

Source-level attribution and licenses are in `provenance/catalog.json` and the pinned inputs in `provenance/objects.csv`. See `provenance/ani_reference.json` and `provenance/ani_force_labels.json` for the ANI-2x alignment. This is a private research build. Review each source's terms and cite the underlying datasets before redistribution. No blanket license is granted.
