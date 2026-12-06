# Step 04 — Language-conditioned in-context segmentation

## Objective and scope

Determine whether language-conditioned visual similarity improves training-free in-context segmentation when the same annotated reference and unannotated target are paired with different instructions (same color, same shape, same material).

Steps 02–03B established conditional correspondence using supplied target object masks. This step removes that oracle input: automatically discover target regions using frozen DINOv3 and INSID3's clustering mechanism, encode their masked crops with frozen CLIP, then compare ordinary cosine similarity against CLAY. Both methods independently score every discovered region and reconstruct the predicted mask by taking the union of accepted regions.

**Instructions to Codex:** Implement, execute, validate and report only this experiment. Write the necessary implementation yourself, reuse existing code and repository conventions, and keep the experiment minimal. No training or fine-tuning, new prompt banks, backbone comparisons, dense CLIP matching, additional region generators, seed-based filtering or aggregation, or hyperparameter searches beyond the specified development-set mask-threshold calibration. Stop after reporting results.

## 1. Experimental configurations

| Component | CLIP cosine baseline | CLIP + CLAY conditional segmentation |
| --- | --- | --- |
| Target region discovery | DINOv3 agglomerative clustering | Identical cached clusters |
| Reference representation | Global projected CLIP embedding of masked crop | Identical embedding |
| Target representation | Global projected CLIP embedding of each masked cluster crop | Identical embeddings |
| Region scoring | Ordinary cosine similarity | CLAY condition-specific cosine similarity |
| Text instruction | Not used | Selects the fixed attribute bank |
| Region selection | Independent score threshold | Independent score threshold |
| Mask reconstruction | Union of accepted cluster masks | Same procedure |

DINOv3 supplies the structural partition; CLIP supplies the visual representation for correspondence. The sole difference in the region-scoring mechanism is CLAY conditioning. Calibrate a mask-selection threshold separately for each method using the same development protocol, and evaluate threshold-independent pixel AP as the primary controlled comparison.

Do not use backward correspondence, candidate localization, single-seed selection, cross-similarity × self-similarity aggregation, positional debiasing, CRF or other mask refinement. Every nonempty discovered region is a candidate, including background regions and disconnected or fragmented clusters. Do not select candidates using the instruction before scoring. The simplified pipeline is INSID3-inspired region discovery, not a reproduction of the complete INSID3 method.

## 2. Dataset, development split and leakage prevention

- Preserve `datasets/CLEVR/pilot/`, its manifests, all original images/masks, preparation code and results from Steps 01–03B. Use the existing 100 pairs (300 episodes) as the fixed pilot evaluation set. Do not remove difficult pairs or change the instructions.
- Prepare a separate development manifest containing 20 reference–target pairs (60 episodes), sampled deterministically with seed 43 from unused scenes in the existing converted CLEVR pool. Reuse Step 01's eligibility criteria and manifest conventions, including the exclusive-positive and area constraints. All development reference and target scenes must be mutually disjoint and disjoint from every reference and target scene in the evaluation set. Store only new manifests and necessary evaluation masks in `datasets/CLEVR/segmentation_dev/`; reference the existing RGB/instance files instead of duplicating them. Do not modify the original pilot. If there are insufficient valid pairs, report the blocker rather than silently relaxing constraints or using evaluation scenes for calibration.
- Use only the reference RGB image, its designated binary reference mask, target RGB image and (conditional method only) the instruction for inference. The candidate regions must be generated entirely from target RGB. Do not use the target instance-ID image, target boxes, object count, object masks, attribute codes, positive IDs or union ground truth to generate, encode, filter, score or select regions. Keep evaluation-only data separate from inference inputs, preferably via a minimal sanitized manifest containing only the allowed fields.
- Development labels may be used for pair construction and the specified threshold calibration only. Evaluation labels may be accessed only after all evaluation scores, thresholds and binary predictions have been saved and frozen, for metric computation, oracle diagnostics and visualization. Existing oracle-assisted target feature caches and gallery means must not enter this pipeline. Do not use earlier per-pair results to select settings or examples.
- Record manifest checksums and verify scene disjointness. Use the same pairs and targets for all methods and all three instructions. Development and evaluation results must be reported separately.

This is a fixed synthetic pilot previously used for correspondence diagnostics, not a fresh independent test of generalization. The development split prevents new mask-threshold tuning on the evaluation labels; it does not erase the earlier pilot-driven design decisions.

## 3. Shared target region discovery

- Use the official pretrained DINOv3 ViT-L/16 backbone (LVD-1689M), matching the main INSID3 configuration. Consult [INSID3 Section 3.2 and Appendix B](https://arxiv.org/abs/2603.28480), its [official implementation](https://github.com/visinf/INSID3), particularly `utils/clustering.py` and the target feature extraction in `models/insid3.py`, and [official DINOv3 weights](https://github.com/facebookresearch/dinov3). Pin the resolved repository commits and checkpoint identity/checksum. Reuse locally available official weights if present; if gated access prevents extraction, report the blocker instead of substituting an unapproved backbone.
- Reuse the `lgics` environment and existing device convention (physical GPU 1 for feature extraction if available). Use frozen models in evaluation mode, gradient-free inference. Install only necessary compatible dependencies; do not install the whole INSID3 evaluation stack or downgrade existing CLIP dependencies. Record software versions and device. Avoid large unnecessary copies of cached data.
- Follow INSID3's released target-image preprocessing and dense feature extraction, with the default 1024 × 1024 input size, original (not position-debiased) L2-normalized patch embeddings, excluding special tokens. Verify the exact normalization, token layout and spatial mapping against the pinned source. Keep a single fixed resolution throughout the experiment. Report memory/runtime limitations if this configuration is not feasible; do not silently change resolution or backbone.
- Follow the released cosine-distance agglomerative clustering implementation: average linkage, no predefined cluster count, clustering similarity threshold τ = 0.6 (cosine distance cutoff 1 − τ = 0.4). This is separate from the later region acceptance threshold. Do not tune clustering granularity on development or evaluation labels. Reuse the released clustering behavior rather than adding spatial constraints, connected-component splitting, merging, size filters or background removal.
- Convert the patch-grid cluster labels into a disjoint integer label map at the original target RGB resolution using nearest-neighbor label resizing with the inverse preprocessing geometry. Assign stable cluster IDs; do not treat any particular cluster ID as background. Retain all clusters with nonzero area at the original resolution; record any patch clusters lost in resizing. Check that the resulting masks are nonempty, mutually disjoint, and cover every original pixel. Record cluster counts, areas and bounding boxes. Cache the original-resolution cluster maps once per unique target scene, shared across both methods and all instructions. No labels from the CLEVR target annotations may enter this stage.

## 4. Shared CLIP region embeddings

- Reuse the Step 02 frozen CLIP ViT-B/16 checkpoint `openai/clip-vit-base-patch16`, revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`, and its exact image processor and crop preprocessing. Verify the revision and embedding metadata against the existing cache.
- For each reference, use the designated binary mask. For each discovered target cluster, use its predicted binary cluster mask. Make a tight bounding-box RGB crop from the original-resolution image, replace pixels outside the mask with neutral gray (128, 128, 128), pad to a square with the same gray without aspect distortion, then apply the unchanged CLIP processor. Do not draw outlines or labels into crops. Keep all nonempty clusters, including small fragments and background; do not silently discard difficult regions.
- Extract the projected global 512-dimensional image embeddings, L2-normalized in float32, once per reference and discovered target cluster. Batch extraction and cache features with stable scene/region IDs and the cluster-map provenance. The existing evaluation reference embeddings may be reused only after verifying their checkpoint and preprocessing and extracting the reference-only subset; alternatively re-encode all references once using the identical procedure. Never reuse any Step 02 target object embeddings.
- Inspect four fixed examples of discovered clusters and their masked crops. Record the actual target cluster counts; unlike the oracle-assisted experiments, the count is not known in advance and must not be forced to match the number of CLEVR objects.

## 5. Region scoring and prediction

### CLIP cosine baseline

Compute the ordinary dot product of the normalized reference feature and each target cluster feature. For any given pair, the raw scores are identical for color, shape and material. Do not use the instruction, attribute identity or value to score or threshold this method.

### CLIP + CLAY conditional segmentation

- Reuse the existing `similarity/clay.py` geometry, validated in Steps 03 and 03B. Reuse the original frozen color and shape lists in `text_conditioning/clay_prompts.json` and the frozen appearance-oriented material list in `text_conditioning/material_appearance_prompts.json`. Verify checksums against the earlier results (the reported material bank SHA-256 is `1ff2a7a0afcc8ac867b5b9c2fc2125859ca10361d6630d1237aaf7793b02669b`). Do not regenerate or tune prompts; if a bank is unavailable or mismatched, report it. Keep the matching CLIP text encoder and tokenizer unchanged. Reuse verified text features/bases or reproduce them from those exact banks.
- Use the same centered hyperspherical tangent-space SVD and rank 50 as before. Compute the normalized text mean, log-map, centered SVD basis, and record numerical rank. Preserve the previously validated convention for numerical rank truncation, projection, normalization and float64 geometry. No tuning.
- Recompute the gallery visual mean from newly discovered target cluster embeddings, not the oracle object embeddings from the previous steps. Use one normalized mean of all unique target-cluster features in each split, equally weighting each cluster and excluding reference features. Use the full development gallery for development scoring and the full evaluation gallery for evaluation scoring. Freeze each split's mean across all conditions and pairs within that split. This retains the CLAY transductive gallery-level protocol using only unlabeled target RGB-derived features; it is not independent single-image inference. Development and evaluation means may differ, which should be documented as a potential calibration shift.
- For each bank and split, recompute the two-Householder alignment parameters from that split's gallery mean and the matching text mean. Apply the same alignment, spherical logarithm map and orthogonal projection to reference and target features, normalize the projected vectors and compute their cosine similarity. Cache the subspaces, alignment parameters and all three scores per cluster. Fail visibly on nonfinite or degenerate features rather than silently dropping clusters or switching methods.
- Select the bank solely according to the given instruction's attribute type, not its value. This experiment tests fixed instruction-conditioned similarity, not general free-form language understanding.

### Shared mask reconstruction and calibration

- For each pair and method, construct an original-resolution continuous score map by assigning each pixel the raw cosine score of its cluster. Use the same cluster-to-pixel reconstruction for both methods. No interpolation or per-image min–max normalization of scores; retain the raw score scale. Each pixel has exactly one score.
- On the 60 development episodes only, choose **one global acceptance threshold per method**, shared across all three conditions. Use the same deterministic search protocol: evaluate the grid from −1.00 to +1.00 inclusive in increments of 0.01, plus an accept-none option. Select the threshold maximizing the unweighted mean episode foreground IoU over all development episodes; break ties by the highest threshold. Use the criterion score ≥ threshold. Record the full development threshold curves, chosen values and metrics. The methods need not have numerically identical thresholds because their score distributions differ. Do not calibrate separately by attribute or use the true number of positives.
- Freeze both thresholds and all configuration before evaluating the original pilot. For each episode, output the binary union of every cluster satisfying the threshold. Allow empty predictions. Do not require a seed or force any cluster to be accepted. The baseline must produce exactly the same score map and binary mask for all three instructions of a pair.
- Save scores and binary predictions before loading evaluation labels. Do not retune thresholds, prompt banks, clustering or any other setting after observing evaluation results.

## 6. Evaluation and diagnostics

Evaluate all 300 original episodes at the original 240 × 320 RGB resolution. Include every pixel, including background, in the evaluation; do not restrict metrics to known foreground or object instances.

- **Primary:** pixel-level non-interpolated AP computed separately for each episode from its raw score map and binary union ground truth, grouping exact score ties. Report mean pixel AP per condition and overall, with equal episode weight. This tests matching quality independently of mask-threshold calibration. Report mean foreground prevalence (random-ranking context, not an exact random-AP calculation).
- **Secondary:** mean episode foreground IoU (mIoU) and mean Dice of the frozen binary predictions, per condition and overall. Do not use background-class IoU in the average. Ground truth is nonempty by construction; an empty prediction scores zero IoU and Dice. Report empty-mask frequency as context.
- **Paired comparison:** join by episode ID and report conditional-minus-baseline absolute percentage-point differences for pixel AP, mIoU and Dice, with counts of improved/tied/declined episodes for pixel AP and IoU. Use a paired percentile bootstrap with 10,000 resamples, seed 42, sampling pair IDs with replacement and retaining all three conditions together for overall metrics (per-condition intervals use the same pair-level resamples). Report 95% confidence intervals for the gains; state that they are conditional on this pilot, frozen banks and gallery alignment.
- **Instruction-dependence check:** for each evaluation episode, compare pixel AP under the correct condition against the same score maps under the two wrong conditions with the ground truth held fixed. Report the full 3 × 3 true-condition versus used-bank mean AP matrix, correct-minus-mean-wrong gaps per condition and overall. Optionally report how often the conditional binary masks change across instructions, using the fixed threshold; mask change alone is not evidence of correctness. No additional inference or threshold search is needed.
- **Oracle cluster-selection diagnostic (evaluation only):** compute the maximum foreground IoU achievable by any union of the fixed discovered cluster partition for each episode. Count the ground-truth-positive pixels and total pixels in each cluster; sort clusters by descending positive-pixel fraction and evaluate cumulative unions including the empty union. The best prefix gives the optimal achievable IoU for a disjoint partition (ties do not affect the optimum). Report mean oracle IoU per condition and overall, and the gap between each method's IoU and that ceiling. This uses target labels solely after predictions are frozen; it is not an inference method or a competing segmentation configuration. A low ceiling indicates structural limitations, while a large gap to a high ceiling suggests limitations in scoring or thresholding; the gap does not by itself distinguish these factors.
- Report all conditions, including material, even if they fail to improve. Previous object-level mAP and current pixel-level mAP are different metrics and must not be directly compared as if the numbers were equivalent.

## 7. Implementation, execution and validation

Use minimal purpose-specific files and existing helpers; suggested paths:

| Path | Responsibility |
| --- | --- |
| `data_preparation/prepare_segmentation_dev.py` | Separate development episode manifest, reusing Step 01 sampling rules |
| `region_discovery/discover_dinov3_clusters.py` | Frozen DINOv3 target clustering and label-map cache |
| `feature_extraction/extract_cluster_clip_features.py` | Shared masked-crop feature extraction and index |
| `similarity/clay.py` | Reuse existing validated CLAY implementation |
| `evaluation/evaluate_conditional_segmentation.py` | Score, calibrate, predict, evaluate, diagnose and produce report |

Do not create a generic `scripts/` directory, copy whole upstream frameworks, or unnecessarily restructure previous steps. Keep model/checkpoint paths, devices, batch sizes and output roots configurable. Save this plan under `docs/plans/` and add a concise README section with commands and output paths.

1. Verify the old artifacts, dataset and frozen prompt-bank checksums; record them before execution. Prepare and validate the separate development split. Resolve and pin model weights and code before scoring.
2. Smoke-test region discovery and feature extraction on the first four sorted development pairs (12 episodes), saving smoke outputs separately. Verify spatial alignment, cluster partition coverage, IDs, nonempty crops, finite unit CLIP features and CLAY projection/alignment geometry. A smoke-gallery mean is temporary for numerical checks only; use the complete split means for final scoring. Do not use smoke results to select settings.
3. Run full development extraction, scoring and threshold calibration; freeze the configuration, thresholds and provenance. Run full evaluation extraction and scoring/prediction with the frozen settings and the unlabeled evaluation gallery mean. Save score maps or reconstructible cluster scores and masks before evaluation label access.
4. Verify 20 development pairs/60 episodes and 100 evaluation pairs/300 episodes; no missing target scenes, clusters, predictions or scores. Confirm identical cached cluster IDs, reference/target embeddings, spatial geometry and masks where expected across configurations. Check raw scores and mask reconstruction against independent calculations on a subset. Verify baseline invariance across instructions, threshold selection from development metrics only, prediction values in {0, 1}, and absence of skipped regions. Independently recompute episode AP/IoU/Dice and paired statistics from saved artifacts. Verify the oracle IoU is at least as large as either predicted IoU for every episode (within numerical tolerance); check its algorithm against exhaustive subset evaluation on small synthetic partitions.
5. Produce one compact preview for the first four sorted evaluation pairs, selected by ID rather than performance. Show the annotated reference (contour only, no alteration of reference RGB), original target, discovered cluster partition, and ground truth versus baseline and conditional predictions for each instruction. Use clear labels and optionally include score maps; show poor cases as well as successful ones, without hand-picking. Inspect for color preservation, spatial alignment, fragmentation, and background false positives.
6. Verify checksums of the original manifests/data, prompts and earlier experiment outputs after execution. Record changes to dependencies or source files, actual settings, runtimes, validation status, and blockers. Improvement is not a requirement for validation.

## 8. Deliverables and stopping point

Keep new generated artifacts under `results/conditional_segmentation/` (with `smoke/`, `dev/` and `evaluation/` subdirectories where appropriate) and out of Git. Use simple self-describing files, with no needless duplication of inputs. At minimum save:

| Artifact | Contents |
| --- | --- |
| `config.json` | Frozen checkpoints/commits, preprocessing, clustering, banks/checksums, split identities, rank and settings |
| `clusters/` and cluster index | Original-resolution integer cluster maps and scene/cluster metadata for each split |
| `features.npz` or split-specific equivalent | Reference and discovered-cluster CLIP embeddings and stable identifiers |
| `condition_subspaces.npz` or split-specific equivalents | Text features, bases, gallery means and alignment parameters |
| `threshold_calibration.csv` and `thresholds.json` | Development-only IoU curves and frozen thresholds |
| `cluster_scores.csv` (per split) | All reference/target cluster scores with pair IDs; ordinary cosine and three CLAY scores, sufficient to reconstruct every score map |
| `predictions/` | Lossless original-resolution binary prediction masks indexed by method and episode |
| `episode_metrics.csv` | Per-episode metrics, paired differences, incorrect-conditioning and oracle diagnostics |
| `summary.json` | Development and evaluation counts/metrics, per-condition/overall comparisons, confidence intervals, conditioning matrix, oracle ceilings, runtime and validation |
| `preview.png` | Four-pair qualitative comparison |

Report actual commands, model versions, development calibration results, cluster counts, evaluation metrics, paired gains and confidence intervals, qualitative findings, validation status, any deviations/blockers and artifact paths. Package a compact report with summary, metrics, scores, threshold information and preview for review; retain the full caches and masks locally for reproducibility.

**Definition of done:** A validated, controlled comparison of ordinary and language-conditioned region matching on automatically discovered target regions, producing segmentation masks without target annotations during inference.

**Interpretation:** If conditional matching improves pixel AP and binary segmentation, it supports the hypothesis that language can redefine correspondence in this simplified training-free pipeline. If gains are small or absent, use the oracle ceiling, wrong-condition results and calibration diagnostics to identify plausible bottlenecks without changing the experiment. Part-level clustering may not preserve whole-object shape; poor results need not imply failure of the underlying text-conditioned representations. The experiment is synthetic, uses fixed instruction banks and development-label threshold calibration, and does not establish natural-image generalization, superiority over complete in-context segmentation methods, or methodological novelty.

Stop after Step 04 and await review. Do not start further diagnostics or architectural modifications automatically.
