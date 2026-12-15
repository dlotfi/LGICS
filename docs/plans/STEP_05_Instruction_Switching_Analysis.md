# Step 05 — Instruction-dependent cluster ranking and selection

## Objective

Extend the existing Step 04 CLEVR analysis in response to Professor Harry Yang's feedback:

> For a first check, hold the candidate regions and image pairs fixed and compare the correct instruction, a deliberately wrong instruction, and no instruction. The useful result is whether changing the instruction makes the selected region change in the expected direction.

Table 3 of the research note already reports the correct/wrong/no-conditioning comparison using pixel AP. This follow-up must evaluate **candidate-cluster ranking, binary cluster selection, and whether selections change correctly when the instruction changes**, rather than relying primarily on pixel-level segmentation performance. Imperfect candidate boundaries should not prevent a predominantly relevant cluster from receiving credit as a correct selection.

Keep this a small retrospective diagnostic of the existing experiment. Do not develop a new method, train models, tune thresholds, change the partition, construct new prompt banks or prepare another dataset.

## 1. Reuse the frozen Step 04 experiment

- Inspect the existing project structure, implementation, configuration, score tables, cluster maps, saved predictions and CLEVR manifests. Reuse existing utilities and the `lgics` environment.
- Use exactly the original 100 evaluation reference–target pairs, each with the same annotated reference object and three criteria (color, shape and material): 300 episodes and 2,793 unique target clusters.
- Preserve the original DINOv3 partitions, cluster IDs, CLIP crop preprocessing and embeddings, CLAY alignment, Step 03 color/shape banks and Step 03B appearance-oriented material bank. Keep the original raw scores for unconditional cosine and all three CLAY banks.
- Read the frozen acceptance thresholds from Step 04's `thresholds.json` (cosine: 0.88; CLAY: 0.32). Use the original score >= threshold rule. Apply the same CLAY threshold to all three banks. Do not normalize scores per image, recalibrate thresholds or use a ground-truth-dependent cutoff for inference.
- Reconstruct one selected cluster-ID set and its binary union mask per pair for each of the four conditions (none, color, shape, material). Save these before evaluating against target annotations. Reuse these predictions in every subsequent analysis. A wrong bank is another valid criterion's bank, not a random or meaningless prompt.
- Prefer saved cluster label maps and raw scores. If an indispensable artifact is missing, search the original local caches first. Regenerate only what is required with the exact frozen Step 04 pipeline, verify cluster ID/spatial correspondence and reproduction of saved results, and document the regeneration. If equivalence cannot be established, report the blocker; do not silently substitute new partitions or tune to reproduce published numbers.
- Use target labels only to evaluate predictions and produce diagnostic visualizations. Never use them to change scores, rankings, selected clusters, thresholds or partitions.

## 2. Establish ground-truth cluster relevance

For each target cluster C and each intended criterion c, use the union G_c of all ground-truth target objects satisfying that criterion. Compute the foreground purity:

$$q_c(C) = \frac{|C \cap G_c|}{|C|}.$$

Use the cluster area as the denominator, not object area or cluster-to-object IoU. A small fragment entirely inside a relevant object is a positive cluster. A cluster can be relevant under multiple criteria. Keep background and all nonempty clusters in the evaluation; do not filter candidates by their purity before inference.

Use these fixed diagnostic labeling schemes:

| Scheme | Relevant (positive) | Irrelevant (negative) | Ambiguous / excluded |
|---|---|---|---|
| **Primary: majority overlap** | q >= 1/2 | q < 1/2 | None |
| Sensitivity: two-thirds overlap | q >= 2/3 | q < 2/3 | None |
| High-confidence diagnostic | q >= 2/3 | q <= 1/3 | 1/3 < q < 2/3 |

Use integer area comparisons at the boundaries to avoid rounding ambiguity. The 50% convention includes exact ties; report their count. In the high-confidence scheme, exclude ambiguous cluster/criterion labels only from evaluation, not from inference or pixel-level metrics. For a switching comparison, a cluster must have nonambiguous labels under both criteria to be included. Report eligible and excluded counts so that results from different schemes are not mistaken for directly comparable populations.

Store one cluster record per pair/cluster ID, with area, foreground intersection counts and purities for each criterion, diagnostic labels, all four raw scores, rankings and selected flags. Also store background overlap and nonmatching-object overlap if available from the existing instance maps; these help inspect mixed clusters.

Report positive/negative/ambiguous counts, positive prevalence, and the number of episodes with zero positive clusters for each criterion and labeling scheme. Give clusters equal weight regardless of pixel area within each episode. These diagnostic labels are not unique semantic ground truth or the IoU-maximizing oracle; they operationalize predominantly relevant regions and remain dependent on the fixed partition. Do not optimize the purity thresholds using evaluation results.

## 3. Experiment A — Instruction-conditioned cluster ranking and selection

For each of the 300 intended-criterion episodes, compare all four score/selection conditions against the same cluster relevance labels. Use identical eligible candidates for every condition. This yields 1,200 episode/conditioning comparisons per labeling scheme.

### 3.1. Threshold-independent cluster ranking

- Compute non-interpolated **cluster AP** from the raw scores and binary relevance labels, with exact score ties grouped, using the same AP convention as Step 02. Each candidate cluster contributes equally, not in proportion to its area.
- Report cluster top-1 hit rate as a supporting diagnostic; use the highest-ranked eligible cluster, breaking exact score ties by ascending numeric cluster ID, and report tie counts. Excluding ambiguous candidates in the high-confidence diagnostic is evaluation-only.
- Average AP and top-1 over episodes with at least one eligible positive cluster. Report valid sample counts and the positive prevalence (random-ranking context); do not treat an undefined AP as zero or perfect performance.

### 3.2. Thresholded cluster selection

From the already frozen selected-ID sets and diagnostic relevance labels, compute cluster TP, FP, FN and TN. Report precision, recall, **F1**, balanced accuracy and counts of empty selections. Compute F1 as 2TP / (2TP + FP + FN).

Use equal-episode averaging for the principal cluster AP, precision, recall, F1 and balanced accuracy summaries. For the main precision/recall/F1 comparison, use episodes with at least one eligible positive cluster, consistently across the four conditions. In those episodes, an empty eligible selection has recall and F1 equal to zero; its precision is undefined. Balanced accuracy requires both eligible positive and negative clusters. Report valid denominators for every metric, and separately report the frequency and number of false selections in episodes with no eligible positives. Also save pooled TP/FP/FN/TN counts across all eligible clusters as a complementary diagnostic. Do not silently score undefined metrics as successes.

### 3.3. Conditioning matrices and comparisons

Produce complete 3 x 4 **cluster AP and cluster F1 conditioning matrices** for each labeling scheme. Rows are intended criteria (color, shape, material); columns are applied conditioning (none, color, shape, material). The corresponding criterion's bank is correct, the other two are wrong, and ordinary cosine is the no-instruction baseline.

For the primary labeling scheme, report per-criterion and overall correct, mean wrong and no-instruction AP/F1; paired gains in percentage points; and the counts of improvements, ties and declines for correct versus mean wrong and correct versus no instruction. Also report the percentage of valid episodes where correct conditioning is strictly better than both wrong banks, and the percentage where it is best including ties. Save the corresponding precision, recall, balanced accuracy and top-1 summaries. Report the two alternative banks individually in the matrices rather than hiding them in their mean.

For the two sensitivity schemes, repeat the same calculations and give a compact comparison of the principal conclusions, with eligible counts. Do not select the scheme that produces the largest gain.

## 4. Experiment B — Directional instruction switching at cluster level

For each fixed image pair, consider the three criterion comparisons color -> shape, color -> material and shape -> material (300 comparisons). These orientations are a fixed convention; they cover both activation and deactivation. Do not count reverse comparisons as independent evidence.

### 4.1. Cluster transition confusion matrix (primary)

For each eligible cluster, compare its ground-truth relevance and frozen selection under the two criteria A and B. Use the same four transition categories for expected and actual behavior:

| Relevance under A | Relevance under B | Expected transition |
|---|---|---|
| 1 | 0 | Deselect (1 -> 0) |
| 0 | 1 | Select (0 -> 1) |
| 1 | 1 | Retain (1 -> 1) |
| 0 | 0 | Reject (0 -> 0) |

Classify the actual transition using the two binary selection flags, in the same order. Construct a genuine **4 x 4 cluster transition confusion matrix**: rows are expected transitions; columns are observed transitions. Save raw counts and row-normalized percentages. Produce matrices overall and separately for each criterion comparison, for CLAY and the unconditional control.

Report recall for each transition class, macro-F1 across supported transition classes, and overall transition accuracy as supporting information. For macro-F1, use pooled confusion counts and include classes with nonzero ground-truth support; state the class convention. Report unsupported rows as undefined, not zero or perfect. In particular, emphasize correct activation and deactivation, because correctly rejecting numerous background clusters could otherwise dominate overall accuracy.

For select and deselect transitions also report precision and F1 (one class versus all others) and mean per-pair transition recalls where the expected class exists. Report the valid pair counts. Distinguish a transition requiring both initial and final selection states to be correct from merely ending in the correct state. Repeat the transition analysis at both sensitivity labeling schemes; report coverage.

For the no-instruction control, use the very same unconditional selected-ID set for A and B. It can only retain or reject. Correct activation/deactivation recall must be zero wherever the corresponding expected transitions exist. Do not artificially make the baseline responsive.

### 4.2. Expected versus actual additions/removals

Let R_A and R_B be the sets of relevant cluster IDs under the two criteria, and S_A and S_B the corresponding selected-ID sets, restricted to jointly eligible clusters for evaluation.

- Expected additions: R_B minus R_A; actual additions: S_B minus S_A.
- Expected removals: R_A minus R_B; actual removals: S_A minus S_B.

For both directions, report precision, recall and F1 from the intersection of expected and actual changed-ID sets, counting clusters equally. Report the mean F1 across valid directions and the fraction of pair comparisons with nonempty expected changes. If no change is predicted where change is expected, recall and F1 are zero and precision is undefined. If expected change is empty, recall is undefined; F1 is zero for a nonempty actual change, and undefined if both are empty. Record all valid counts.

Also report the frequency of any change in the full selected-ID sets and their Jaccard overlap (both empty = 1, with empty cases counted separately). These measure responsiveness, not correctness. The transition confusion matrix already captures whether shared relevant clusters are preserved and irrelevant ones remain rejected.

### 4.3. Rank reversal of competing clusters (primary, threshold-independent)

This test distinguishes changes in the similarity ranking from changes caused by thresholded selection.

For each image pair and criterion comparison A/B, identify A-only relevant clusters (positive under A, negative under B) and B-only relevant clusters (negative under A, positive under B). Enumerate the Cartesian product of these two sets. For each competing cluster pair (i, j), with i A-only and j B-only, a correct strict reversal requires both:

- Under bank A: score_A(i) > score_A(j).
- Under bank B: score_B(j) > score_B(i).

Report the fraction of competing pairs satisfying both inequalities, the fraction satisfying each inequality separately, and tie counts (ties are not strict successes). Compare scores only **within** the same bank; do not subtract raw scores across different CLAY spaces. The no-instruction control uses its same ranking twice and cannot produce a strict reversal.

Compute reversal accuracy within each valid image/criterion comparison, then average equally across those comparisons; report by criterion pair and overall. Also report the number of competing cluster pairs, valid image comparisons, and how often one or both exclusive cluster sets are empty. Do not treat the Cartesian-product pairs as independent samples. Repeat for the sensitivity labeling schemes using their jointly eligible clusters.

### 4.4. Uncertainty and interpretation

For the primary labeling scheme, use 10,000 paired bootstrap resamples of the 100 image pairs (seed 42), retaining all criteria, clusters and switching comparisons for each resampled pair. Report 95% percentile intervals for correct-minus-mean-wrong and correct-minus-no-instruction cluster AP/F1, rank reversal accuracy, activation/deactivation recall and mean cluster change F1. Recompute the aggregate using the same weighting and valid-sample rules in each resample; report any undefined resamples. No independence assumption across clusters or criteria within a pair.

Separate three findings: correct ranking, correct thresholded selection, and correct directional switching. An instruction can change a ranking correctly without changing the selected set at the frozen threshold. Do not present any of these measures as proof of attribute disentanglement or as independent of the quality of the candidate regions.

## 5. Supporting pixel-level segmentation analysis

Retain the original dense segmentation evaluation as a secondary comparison. From the same four frozen predictions, evaluate each against all three intended ground-truth masks. Produce the three complete 3 x 4 matrices:

- Mean pixel AP (threshold-independent; reproduce existing Step 04 results, using score maps with the original AP convention).
- Mean foreground IoU (new off-diagonal results).
- Mean Dice (new off-diagonal results).

Use equal-episode means, not pooled pixel ratios; include all pixels and no diagnostic purity filtering. Save the 1,200 comparison rows. Report correct, mean wrong and no-instruction results per criterion and overall, with paired gains and pair-level 95% bootstrap intervals for IoU and Dice. Report strict-best and best-including-ties counts. Empty predictions against nonempty ground truth have IoU and Dice zero.

As compact supporting switching diagnostics, compute the pixel-level addition/removal F1 using the same set-difference definitions as Section 4.2, replacing cluster-ID sets with pixel masks. Report shared foreground preservation (fraction of G_A intersect G_B selected by both predictions when nonempty) and directional IoU contrast:

$$D_{A,B}=\tfrac12[\operatorname{IoU}(P_A,G_A)-\operatorname{IoU}(P_B,G_A)+\operatorname{IoU}(P_B,G_B)-\operatorname{IoU}(P_A,G_B)].$$

Report the fraction of comparisons for which both constituent differences are strictly positive. The unconditional control has zero contrast. Keep these pixel metrics secondary to cluster-level switching. Reuse the saved best-union oracle IoU as the partition-specific ceiling, where available; do not introduce a new partition or recalibrate inference using diagnostic labels.

## 6. Qualitative evidence — make the candidate clusters inspectable

Use original CLEVR images, actual cluster maps, actual masked crops and saved scores. Do not recreate experimental images or use AI-generated figures. Preserve the reference RGB pixels using a contour-only annotation where possible. Maintain consistent colors, IDs and legends across all conditions for the same pair.

### 6.1. Compact research figures

Show three evaluation pairs: pair 021 (continuity with the research note), the pair closest to the median mean cluster change F1, and the lowest-performing pair by mean cluster change F1 (primary relevance scheme; resolve ties by pair ID). Exclude undefined means from the median/lowest selection and report their count. If examples overlap, take the next eligible pair by the same rule. These are retrospective illustrations, not representative evidence by themselves.

For every example include:

- Annotated reference, original target image and **the complete fixed candidate partition**, with distinct cluster colors, visible boundaries and unique cluster IDs. Include background and small/disconnected regions. Place labels inside a visible component or use callouts; keep actual IDs, not rank-dependent numbering.
- For each intended criterion, its ground-truth pixel mask and a map of relevant/irrelevant clusters according to the primary purity threshold; show the same partition in every panel.
- The one unconditional selected-cluster map and three conditioned selected-cluster maps. Show cluster classification overlays against each bank's own intended criterion: green TP (relevant and selected), red FP (irrelevant but selected), amber FN (relevant but missed), neutral gray TN (correctly rejected). Use a separate legend and color for ambiguity in any high-confidence display. Keep the underlying image or its contours inspectable.
- Show the final binary masks (or contours), per-condition IoU and cluster F1, and a compact ranking display identifying cluster IDs, relevant clusters and selected clusters. Make the distinction between ground-truth labels and predicted selection explicit.
- Include a short explanation of at least one correct directional switch and one failure to switch or incorrect switch, identifying actual cluster IDs, purities and ranks or selection flags. Do not claim a clean success without verifying the result.

A single crowded figure is not required: split panels into legible figures if necessary. Save a compact preview suitable for sharing with the supervisor, plus full-resolution versions of individual examples.

### 6.2. Detailed diagnostic gallery for all 100 pairs (required)

Automatically generate one per-pair set of diagnostic figures and a corresponding index under `results/instruction_switching/qualitative/`. Do not manually curate the full gallery.

Each pair must have:

- A numbered partition map over the target image, with all candidate regions inspectable. Keep stable IDs and distinguish cluster boundaries from the ground-truth object contours.
- A contact sheet of **every candidate cluster's masked crop as supplied to CLIP** (reconstruct the original Step 04 masked-crop preprocessing if the crops are not saved). Display the annotated reference crop as context. Show the cluster ID, three foreground purities, four raw similarity scores, four ranks and selection flags, and primary relevance labels. If this is too dense, put the numerical metadata in a legible adjacent table keyed by cluster ID; never omit the actual crops or IDs. Save exact numeric metadata separately in CSV.
- All four complete rankings, with the original scores and accepted/rejected status; mark relevance separately for each intended criterion. Do not reorder or recolor ground-truth labels according to the predictions. Include a compact per-cluster table of the expected and observed transitions for all three criterion comparisons, or provide it in the accompanying per-pair CSV/HTML report.
- Ground-truth masks, relevant-cluster maps, predicted cluster-selection maps, TP/FP/FN/TN overlays and reconstructed final masks. Use separate panels or files rather than shrinking text. The unconditional prediction remains identical across criteria, although its error overlay changes with the intended ground truth. Wrong-conditioning selections can be inspected against another criterion's relevance map; save all cross-condition classifications in the numeric data.

Include all 100 pairs in the index, with links to their partition figures, crop sheets and selection diagnostics, and brief metrics (cluster AP/F1, switching performance, IoU). Use simple PNG figures and a Markdown or static HTML index; no interactive application is required. Visually inspect the three compact examples and a few full-gallery pages, checking that the overlays and displayed IDs agree with the saved data.

## 7. Implementation and validation

- Save this revised plan in `docs/plans/`. Implement a single evaluation entry point in the existing `evaluation/` directory, e.g. `evaluation/evaluate_instruction_switching.py`, reusing the existing AP, mask and visualization utilities. Put all new outputs in `results/instruction_switching/`. Add a concise README entry with commands and output paths; keep earlier experiment code and results unchanged except for necessary reusable additions.
- Smoke-test the first four sorted evaluation pairs under `results/instruction_switching/smoke/`. Use the original full-gallery scores and frozen thresholds; do not recompute the CLAY alignment from the smoke subset. Inspect cluster maps and crops and check ID alignment, original-resolution partition coverage, nonempty clusters, purities and prediction reconstruction.
- Test diagnostic labels at exact 1/3, 1/2 and 2/3 boundaries and with mixed/background clusters. Test AP ties and no-positive episodes; F1 with empty predictions; perfect, absent, reversed and spurious selection changes; shared relevant clusters; ambiguous labels; and strict rank reversal including ties. Verify that swapping A/B interchanges activation/deactivation and preserves combined change F1 and strict rank reversal accuracy.
- Full-run checks: 100 pairs, 300 original episodes, 2,793 unique clusters, 8,379 cluster/criterion labels before any diagnostic exclusions, 400 frozen predictions, 1,200 cross-conditioning comparisons per scheme, and 300 criterion-pair comparisons (with two change directions). For the primary and two-thirds schemes, the pooled transition matrices across three criterion comparisons must account for all 8,379 cluster/comparison instances per method. High-confidence matrices must account for the jointly eligible subset; report excluded counts. Each prediction must be a union of original clusters. No instruction must produce no selected-ID changes and no strict rank reversals. Check the same gallery IDs appear in all score and relevance tables.
- Reproduce the original full pixel AP matrix and original diagonal/unconditional IoU and Dice values within reporting precision:

| Intended criterion | None AP | Color AP | Shape AP | Material AP | None IoU | Correct IoU | None Dice | Correct Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Color | 20.90 | 36.74 | 24.16 | 31.09 | 8.49 | 20.95 | 11.98 | 30.09 |
| Shape | 29.99 | 39.54 | 73.00 | 59.83 | 12.00 | 48.16 | 16.19 | 59.25 |
| Material | 17.77 | 31.88 | 36.93 | 47.95 | 4.94 | 31.51 | 7.42 | 43.76 |

  All numbers are percentages. Overall none/correct: AP 22.89/52.56, IoU 8.48/33.54, Dice 11.86/44.37. Mean wrong AP is 37.24. Differences must be calculated before rounding. Check pixel IoUs against the saved criterion-specific best-union oracle where available. If regression checks fail, diagnose and report the discrepancy rather than modifying the method to match expected results.
- Independently recompute key aggregate metrics from the saved cluster records and predictions; verify matrix totals, row normalization, valid denominators, and consistency of transition counts with additions/removals. Verify that all 100 gallery entries and every candidate crop are present. Fingerprint original artifacts, configuration and banks before and after the analysis and verify that they remain unchanged.

## 8. Deliverables and stopping point

Save in `results/instruction_switching/`:

| Output | Contents |
|---|---|
| `cluster_diagnostics.csv` | Per-cluster IDs, areas, intersections, purities, all diagnostic labels, scores, ranks and selections |
| `cluster_episode_metrics.csv` | Episode/conditioning/scheme metrics, eligibility and confusion counts |
| `cluster_conditioning_matrices.csv` | Cluster AP and F1 matrices for all labeling schemes, with valid counts |
| `cluster_switch_metrics.csv` | Per-pair/criterion-comparison/scheme metrics, transition counts, change F1 and rank reversals with valid denominators |
| `cluster_transition_matrices.csv` | Pooled and criterion-pair 4 x 4 count and row-normalized matrices for CLAY and unconditional cosine |
| `pixel_episode_metrics.csv`, `pixel_conditioning_matrices.csv` | Full pixel AP, IoU and Dice comparisons |
| `pixel_switch_metrics.csv` | Supporting pixel change and directional IoU metrics |
| `summary.json` | Aggregate metrics, paired intervals, valid/undefined counts, frozen settings, source fingerprints and validation status |
| `preview.png` and `qualitative/` | Compact examples and indexed full diagnostic gallery with numbered partitions and all candidate crops |
| `report.md` | Concise results, interpretation, limitations, executed commands and artifact paths |

Save consistently formatted heatmaps for the primary cluster AP/F1 matrices, the CLAY and unconditional cluster transition matrices, and the three pixel conditioning matrices. Include numeric tables as well; label axes and units clearly. The report should lead with cluster-level findings: correct/wrong/no conditioning, strict rank reversal, correct activation and deactivation, preservation and rejection. Then summarize sensitivity to purity definitions, pixel metrics and illustrative successes/failures. Report actual values, including null or negative findings; do not presume diagonal dominance or successful switching.

Conclude by answering whether conditioning helps identify and select predominantly relevant candidate clusters, and whether changing the instruction causes those selections to change correctly. Explain remaining structural ambiguity, unequal cluster sizes and fragmentation, threshold dependence, predefined banks, retrospective analysis and the synthetic pilot's scope. Distinguish diagnostic cluster relevance from oracle-optimal pixel selection. Do not claim free-form instruction understanding, generalization, or superiority over competing methods.

Stop after this follow-up analysis and its report. Do not proceed to new conditional similarity methods, explicit attribute extraction, natural-image experiments, clustering modifications or region refinement.
