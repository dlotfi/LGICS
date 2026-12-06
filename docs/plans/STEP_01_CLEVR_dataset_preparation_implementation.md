# CLEVR pilot dataset implementation plan

## Conversion

- Implement the full preparation in `../../data_preparation/prepare_clevr.py`. Use the source archive at `datasets/CLEVR/clevr_with_masks_train.tfrecords` and write the validated dataset to `../../datasets/CLEVR/pilot`. Expose the input path, output path, conversion limit, and pair count as command-line options.
- Install the pinned `tfrecord`, NumPy, and Pillow dependencies from `../../requirements.txt` into the existing `lgics` Conda environment. Use pip's default upgrade strategy and verify the installed packages with `pip check`. The reader verifies TFRecord checksums and runs on the CPU.
- Follow the [official CLEVR reader](https://github.com/google-deepmind/multi_object_datasets/blob/master/clevr_with_masks.py) and [dataset documentation](https://github.com/google-deepmind/multi_object_datasets#clevr-with-masks). Stream GZIP records and check the 240 × 320 RGB image, 11 mask slots, binary encoding, background slot, and visibility. Preserve source slot IDs in the instance PNGs, with 0 for background.
- Save lossless RGB and instance PNGs. In `scenes.jsonl`, record the scene ID, zero-based source index, and relative file paths. For each visible nonempty object, record its slot ID, pixel area, pixel bounding box with exclusive right and bottom bounds, and the original **color, shape, material, and size** codes. Keep small visible objects.

## Episode selection

- Use Python's seeded random generator with seed 42. Shuffle scenes initially ordered by record index, divide them into disjoint reference and target pools, and select pairs without reusing scenes. Produce 100 pairs from the first 2,000 records. If pair selection falls short, double the conversion limit and repeat until the quota is met or the archive is exhausted.
- Generate one fixed instruction each for color, shape, and material per pair. The text names the relevant attribute category and refers to the marked example. It never contains the example's actual attribute value.
- Require at least one positive and one negative target object for each condition. The reference object and at least one target object matching each condition exclusively must each have an area of at least 100 pixels. Include all visible target objects as candidates and every same-code object in the corresponding mask union.
- Write the episode ID, pair ID, reference scene ID, reference object ID, target scene ID, condition, instruction, candidate object IDs, positive object IDs, and relative ground-truth mask path to `episodes.jsonl`. Attribute codes, positive IDs, and ground-truth unions are evaluation labels. Future model scoring may use only the RGB images, reference object mask, target candidate masks, and instruction.

## Execution and validation

- Inspect the first record's RGB image and slot masks visually and compare its metadata with the decoded source. Start with a separate 64-record smoke run that requests four pairs. Increase the smoke pool if needed, keeping the sampling criteria fixed. Repeat the smoke run and compare episode manifests for determinism.
- Reload the full run's manifests and PNGs. Check file references, dimensions, instance IDs, object areas and bounds, candidate sets, sampling constraints, and exact ground-truth mask unions. Recompute the deterministic pair selection from saved scene metadata. Require 100 unique pairs, 300 episodes, 100 episodes per condition, and no scene reuse.
- Save `summary.json` with scene and object counts, attribute-code distributions, sampling settings, validation status, and separate positive and negative candidate counts for color, shape, and material. Save and visually inspect `preview.png` with four reference annotations and their corresponding target overlays for all three conditions. Publish output from a temporary sibling directory after validation and keep all generated data out of Git.
- Report the commands, measured results, any deviations, and the summary and preview paths. End after dataset validation. Object crops and all model, feature, and scoring work are outside this step.
