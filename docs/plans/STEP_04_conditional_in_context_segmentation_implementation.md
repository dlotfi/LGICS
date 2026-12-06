# Step 04 implementation — Conditional segmentation

The experiment compares one ordinary cosine score and three instruction-selected CLAY scores on the same DINOv3 region partitions. Both methods encode each annotated reference and each discovered region with the pinned Step 02 CLIP crop processor and visual projection.

## Inputs and regions

- Use the converted CLEVR scene pool and seed 43 with the Step 01 eligibility constraints to form 20 development pairs. Reserve the existing 100 pairs for evaluation. Pass reference RGB, designated binary reference masks, target RGB, and stable episode identifiers through sanitized manifests. Each condition key represents its fixed pilot instruction.
- Use the supplied official DINOv3 ViT-L/16 LVD-1689M checkpoint after verifying its SHA-256. Pin DINOv3 source at `6876159a11b4df116f30f667f8c9888617df0751` and INSID3 at `0c165a10cf52ab91f335883d06260de86854adbe`. Load the backbone directly from its pinned source module, which avoids importing the unrelated training and evaluation utilities in the hub entry point.
- Apply the released PIL bilinear square resize to 1024 × 1024 and ImageNet normalization. Run the final DINOv3 layer with CUDA bfloat16 autocast, exclude special tokens, and L2-normalize patch vectors. Call the pinned INSID3 clustering function at cosine similarity 0.6 with average linkage. Invert the direct resize by mapping integer labels to the original dimensions with nearest-neighbor sampling. Keep every surviving label and record lost patch labels, area, and bounding box.
- Re-encode the reference and cluster crops with frozen CLIP in float32. Keep embeddings and maps indexed by stable scene and region IDs. Apply the previous fixed gray-fill and square-padding procedure to every region, including background and disconnected regions.

## Scoring and thresholds

- Reuse frozen rank-50 color and shape bases from Step 03 and material from Step 03B. Validate prompt checksums, checkpoint identity, and projection geometry. Compute one normalized visual gallery mean over all target-cluster embeddings in each split. Recompute the gallery-dependent Householder transformations and apply the existing float64 CLAY logarithm and normalized projection to both references and candidates.
- Score all regions and retain raw cosine values. Calibrate one threshold per method on the 60 development episodes by maximizing mean foreground IoU over the fixed grid and accept-none. Break ties in favor of the highest threshold. Save the frozen settings, curves and selected thresholds before evaluation extraction. Save and fingerprint evaluation scores and binary masks before reading evaluation ground truth for metrics.

## Validation and outputs

- Verify scene disjointness and preserve the original pilot, prompt banks and earlier experiment outputs by checksum. Check upstream preprocessing against the pinned source and use the exact clustering function directly. Inspect four development examples through the smoke cache and verify the full split counts, CLIP norms, partition coverage, cluster provenance and projection geometry.
- Compute non-interpolated pixel AP over all original pixels with exact score ties. Report foreground IoU and Dice, paired bootstrap intervals over pairs, the conditioning matrix with correct-minus-mean-wrong gaps, and exact best cluster-union IoU with method gaps. Verify score reconstruction, baseline invariance, and the oracle bound.
- Save split caches under `results/conditional_segmentation/` and place the combined summary, four-pair contour-only preview and compact report archive at the root of that directory. The [README](../../README.md#step-04--conditional-segmentation) records the commands. Stop after the frozen comparison.
