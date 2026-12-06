# Step 1 — CLEVR dataset preparation

## Objective

Prepare a small evaluation dataset for a training-free pilot on language-guided visual in-context segmentation. The research question is whether language can change which attribute determines visual similarity between an annotated reference object and target objects.

This first experiment isolates region-level correspondence using ground-truth object masks. It is not yet a full segmentation experiment. The immediate goal is preliminary evidence for a short research note, not a comprehensive benchmark.

**Instructions to Codex:** Implement and execute only the dataset preparation described below. Write the necessary code yourself, following the existing repository conventions. Keep the implementation minimal and stop after validation. Do not implement subsequent experimental stages.

## 1. Convert the TFRecord into ordinary files

- Use the existing file `datasets/CLEVR/clevr_with_masks_train.tfrecords`. Do not modify or redownload it.
- Inspect the repository and reuse the existing Python environment where practical. Use CPU-only dependencies for conversion; avoid unrelated package upgrades.
- Follow the [official CLEVR with masks reader](https://github.com/google-deepmind/multi_object_datasets/blob/master/clevr_with_masks.py) and [dataset documentation](https://github.com/google-deepmind/multi_object_datasets). The official reader expects GZIP compression, RGB images of 240 × 320 pixels, and 11 entity slots including background. Verify these details against the local file before conversion.
- Convert only the first 2,000 records initially. Make the conversion limit configurable, so the pool can be expanded if necessary. Stream the records rather than loading the full archive into memory.
- Save each scene as a lossless RGB PNG at its original resolution, with a corresponding integer-valued instance segmentation PNG (0 for background and positive IDs for objects). Verify the background slot, mask encoding, visibility flags and object-to-attribute alignment. Exclude empty or padded object slots; do not silently discard visible small objects.
- Save scene metadata containing the original record index, relative file paths, object IDs, mask areas, bounding boxes, and color, shape, material and size attribute codes. Preserve original attribute codes rather than guessing their textual meanings.
- Use a single preparation script, suggested path `../../data_preparation/prepare_clevr.py`, and a separate output directory `../../datasets/CLEVR/pilot`. No custom framework or elaborate dataset class is needed.

Suggested output structure:

| Path relative to `../../datasets/CLEVR/pilot` | Contents |
| --- | --- |
| `images/` | Original RGB PNGs |
| `instances/` | Instance-ID PNGs |
| `scenes.jsonl` | Scene and object metadata |
| `episodes.jsonl` | Evaluation episode manifest |
| `ground_truth/` | Instruction-specific binary masks |
| `summary.json` | Dataset statistics and validation results |
| `preview.png` | Visual sanity check |

Do not duplicate images for each episode or precompute object crops at this stage.

## 2. Construct the evaluation episodes

Select 100 reference–target scene pairs using random seed 42. Each pair consists of one annotated reference object and a different target scene. Use disjoint reference and target scene pools and avoid scene reuse across pairs.

Create exactly three episodes per pair, keeping the reference image, reference object mask and target image identical:

- Segment objects with the same color as the marked example.
- Segment objects with the same shape as the marked example.
- Segment objects with the same material as the marked example.

Generate these instructions using fixed templates. Never include the actual attribute value of the reference object in the instruction. No captions, LLM or manual annotation are needed.

For each instruction, identify every visible target object whose corresponding attribute code equals that of the reference object. The union of their masks is the ground-truth segmentation; all other visible target objects are negative candidates.

Accept a pair only if:

- Each of the three conditions has at least one positive and one negative target object.
- For each condition, at least one target object matches that condition but neither of the other two. This ensures distinct ground truths and meaningful competing-attribute distractors.
- The reference object and at least one such exclusive positive per condition have a visible mask area of at least 100 pixels. Retain all other visible target objects in the candidate set, regardless of size.

These are pragmatic sampling constraints for the pilot, not official CLEVR benchmark rules. If the pool does not yield 100 valid pairs, increase the conversion limit rather than silently relaxing the criteria.

Record the episode ID, pair ID, reference scene and object IDs, target scene ID, condition, instruction, candidate object IDs, positive object IDs and ground-truth mask path in the manifest. Use stable IDs and relative paths.

**Prevent information leakage:** Attribute codes, positive IDs and union masks are evaluation labels. In the later experiment, scoring may use the RGB images, reference mask, target candidate masks and instruction, but not the evaluation labels. Target candidate masks are oracle inputs in this diagnostic setting.

## 3. Execute and validate

1. Inspect a decoded record and visually verify its image, instance masks and object attributes against the source.
2. Run a small smoke test in a separate output directory before converting the 2,000-record pool.
3. Run the actual preparation and verify that it produces 100 valid pairs and exactly 300 episodes (100 per condition).
4. Check that all referenced files exist, images and masks align, object IDs match metadata, and every ground-truth mask equals the union of the correct target instance masks. Verify the sampling constraints, disjoint scene pools and deterministic episode selection.
5. Create a compact preview showing four representative pairs. For each pair, show the annotated reference and the same target image with the three different ground-truth mask overlays. Inspect it for alignment and correct instruction-dependent selections.
6. Save a summary with actual converted scene/object counts, valid pair and episode counts, per-condition positive/negative candidate counts, attribute-code distributions, seed, conversion limit, sampling thresholds and validation status. Keep generated data out of version control.

## 4. Report and stop

Report the files created, commands executed, actual dataset statistics, any blockers or deviations from this plan, and whether validation passed. Provide the paths to `summary.json` and `preview.png` for review.

**Definition of done:** A validated plain-file dataset with 100 distinct reference–target pairs and 300 instruction-dependent episodes, ready for frozen-feature correspondence evaluation.

Stop here. Do not download models, extract embeddings, implement CLIP or CLAY, modify INSID3, train models, or run similarity evaluation. Wait for the user to provide the next step.

**Scope note:** This is a custom synthetic pilot sampled from the supplied CLEVR training file, with no training performed. Its results will not establish full segmentation performance, natural-image generalization or methodological novelty.
