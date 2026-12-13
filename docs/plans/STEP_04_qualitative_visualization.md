# Step 04 — Qualitative Visualization and Error Analysis

## 1. Objective

Generate a comprehensive qualitative visualization report for the completed Step 04 language-conditioned in-context segmentation experiment.

The existing preview shows only pair_000 through pair_003 using standalone binary segmentation masks.

The new qualitative report should:

- Enable inspection of all 100 evaluation pairs.
- Demonstrate how different linguistic conditions change the intended segmentation while the visual inputs remain fixed.
- Illustrate the benefits and limitations of language-conditioned visual similarity.
- Distinguish incomplete segmentation of correct objects from incorrect selection of unrelated objects or background regions.
- Provide compact, publication-quality figures suitable for inclusion in a one-to-two-page academic research note.

This task is strictly a retrospective visualization and diagnostic analysis of the completed Step 04 experiment.

Do not conduct new experiments, rerun model inference, regenerate embeddings, change clustering, recalibrate thresholds, modify predictions or introduce segmentation post-processing.

Use the existing saved predictions, evaluation metrics, region partitions, CLEVR images and ground-truth annotations.

## 2. General visualization requirements

Apply the following requirements consistently to every generated qualitative figure, including the complete gallery, selected examples and structural diagnostic figures.

### 2.1. Contour-only mask visualization

Display segmentation results by delineating their boundaries on the original RGB images.

Do not use:

- Semi-transparent colored mask overlays.
- Filled segmentation masks.
- Standalone binary mask panels.
- Image dimming.
- Background replacement.
- Color modification.

Preserving the original visual appearance is particularly important because color, shape and material are the attributes being investigated.

### 2.2. Contour appearance

Use thin white contours with a subtle dark outline to maintain visibility against both light and dark image regions.

Requirements:

- Use the same contour color, thickness and style for ground truth, cosine predictions, CLAY predictions and oracle masks.
- Clearly delineate all disconnected foreground components.
- Preserve the original mask geometry, including internal boundaries and holes where present.
- Do not smooth contours or modify masks using morphological operations.
- Keep contours visible when figures are reduced to fit within an academic document.
- Avoid excessively thick contours that obscure small objects or their appearance.

Use the same contour-only visualization for the annotated reference object.

For empty predictions, display the unchanged target image without a contour. Indicate the empty prediction unobtrusively where appropriate.

### 2.3. Structural region visualization

Preserve the existing categorical color visualization of the DINOv3 region partition.

The distinct colors identify discovered regions rather than segmentation predictions, so contour-only visualization is not required for this panel.

### 2.4. Consistency

Use consistent:

- Image dimensions and aspect ratios.
- Contour rendering.
- Typography.
- Method labels.
- Metric formatting.
- Condition ordering: color, shape, material.

Do not use styling that visually favors one segmentation method over another.

## 3. Complete qualitative gallery

Generate qualitative previews for all 100 evaluation reference–target pairs.

Divide them into 10 gallery images, each containing 10 pairs, ordered by pair identifier.

Preserve the general organization of the original Step 04 preview:

| Reference | Target | DINOv3 regions | Color GT | Color Cosine | Color CLAY | Shape GT | Shape Cosine | Shape CLAY | Material GT | Material Cosine | Material CLAY |

For each pair:

- Display the reference image with the annotated reference object delineated.
- Display the original target image.
- Display the DINOv3 region partition.
- Display the ground-truth segmentation and both predictions for each condition using contours on the original target image.
- Include the pair identifier.
- Include the foreground IoU for each predicted segmentation.

Use grouped column headers for color, shape and material.

Generate the galleries at sufficient resolution for detailed inspection when zooming.

Save them as lossless PNG images.

## 4. Additional diagnostic metrics

IoU is useful for measuring overall segmentation accuracy, but it does not distinguish incomplete coverage of correct objects from incorrect selection of unrelated objects.

For qualitative example selection, calculate additional metrics from the existing predicted masks and CLEVR ground-truth annotations.

Calculate these metrics for both unconditional cosine and CLAY for every evaluation episode.

### 4.1. Pixel-level metrics

Calculate:

- True-positive foreground pixel count.
- False-positive foreground pixel count.
- False-negative foreground pixel count.
- Predicted foreground area.
- Ground-truth foreground area.
- Foreground precision.
- Foreground recall.
- False-positive area relative to ground-truth foreground area.

Use the following definitions:

$$
\mathrm{Precision} = \frac{TP}{TP+FP}
$$

$$
\mathrm{Recall} = \frac{TP}{TP+FN}
$$

$$
\mathrm{FP/GT} = \frac{FP}{TP+FN}
$$

The FP/GT ratio is particularly useful because the intended foreground may occupy only a small fraction of the image.

For empty predictions, report precision as undefined, or use an explicitly documented convention. Empty predictions must never qualify as successful high-precision examples.

### 4.2. Decomposition of false-positive area

Using the original CLEVR instance masks and attribute annotations, distinguish between:

- Predicted pixels belonging to matching objects.
- Predicted pixels belonging to non-matching objects.
- Predicted pixels outside all annotated objects.

For each episode, calculate:

- Non-matching-object pixel count.
- Background false-positive pixel count.
- Non-matching-object area divided by predicted foreground area.
- Background false-positive area divided by predicted foreground area.
- Non-matching-object area divided by ground-truth foreground area.
- Background false-positive area divided by ground-truth foreground area.

Verify that the two false-positive components sum to the total false-positive pixel count, assuming the instance annotations provide a complete, non-overlapping partition of visible object pixels.

If the annotation structure does not permit this exact decomposition, document the limitation.

### 4.3. Object-level coverage

For each visible ground-truth target object, calculate:

$$
\mathrm{Coverage}_j =
\frac{|\widehat{M} \cap M_j|}{|M_j|}
$$

where:

- $\widehat{M}$ is the predicted foreground mask.
- $M_j$ is the visible mask of target object $j$.

Separate matching and non-matching objects according to the requested condition.

Summarize:

- Mean coverage of matching objects.
- Minimum coverage of matching objects.
- Mean coverage of non-matching objects.
- Maximum coverage of non-matching objects.
- Fraction of matching objects with at least 50% coverage.
- Fraction of non-matching objects with at least 50% coverage.

The 50% object-coverage threshold is a descriptive diagnostic, not a standardized benchmark metric.

These statistics should help distinguish selecting the wrong objects from imperfectly delineating the correct ones.

### 4.4. Pair-level aggregation

Aggregate the episode-level metrics across the three conditions for each reference–target pair.

Retain both mean and worst-condition statistics where appropriate, including:

- Mean and minimum precision.
- Mean and minimum recall.
- Mean IoU.
- Mean pixel AP.
- Mean and maximum FP/GT ratio.
- Mean and maximum non-matching-object contamination.
- Mean matching-object coverage.
- Mean oracle IoU.
- Mean CLAY-minus-cosine IoU improvement.
- Mean oracle-minus-CLAY IoU gap.

Calculate pair-level means by averaging the three episode-level metrics rather than pooling all pixels across conditions.

Do not silently treat undefined precision values as perfect precision.

## 5. Selection of scientifically informative examples

Select six examples using the saved evaluation results and the additional diagnostic metrics.

Selection must be deterministic and based on documented quantitative criteria rather than manual selection of visually attractive results.

### Example A — Clean instruction-dependent segmentation

This is the principal candidate for the research note.

Identify pairs satisfying all the following requirements for CLAY across all three conditions:

- Nonempty predictions.
- Foreground precision of at least 85% for every condition.
- Foreground recall of at least 50% for every condition.
- Positive mean IoU improvement over unconditional cosine.

Among eligible pairs, select the pair with the highest mean CLAY IoU.

Use mean matching-object coverage as the first tie-breaker, followed by lower mean non-matching-object contamination.

Report the total number of eligible pairs.

If no pair satisfies the requirements, use the following fallback sequence:

1. Reduce the minimum precision requirement to 75%, retaining the 50% minimum recall.
2. If still no pair qualifies, reduce the minimum recall requirement to 40%.
3. If still no pair qualifies, consider pairs with nonempty predictions, positive mean IoU improvement and at least 25% recall in every condition. Select the pair with the highest minimum precision across conditions.
4. If no pair qualifies under these requirements, report that no suitable clean success example was identified.

Document exactly which selection rule was used.

Do not silently relax the requirements or describe a fallback example as satisfying the original criteria.

The purpose is to identify a case where language-conditioned similarity produces reasonably complete segmentation with minimal incorrect foreground selection across all three instructions.

### Example B — Largest conditional improvement

Select the pair with the largest mean IoU improvement of CLAY over unconditional cosine across the three conditions.

Report its precision, recall and false-positive statistics alongside IoU.

This example demonstrates the magnitude of the improvement but should not automatically be interpreted as clean semantic correspondence.

### Example C — Typical conditional performance

Select the pair whose mean CLAY IoU is closest to the median pair-level CLAY IoU across the evaluation dataset.

This example provides context for the overall performance and helps avoid relying exclusively on exceptional cases.

Report its correspondence and false-positive diagnostics.

### Example D — Correct correspondence but incomplete segmentation

Identify a pair exhibiting:

- Nonempty CLAY predictions for all three conditions.
- At least 80% foreground precision for every condition.
- At least 25% foreground recall for every condition.
- Mean foreground recall below 70%.

Among eligible pairs, prioritize:

1. Lower mean non-matching-object contamination.
2. Higher minimum foreground precision.
3. Higher mean foreground recall.

Report the number of eligible pairs.

If no pair qualifies, report this explicitly rather than selecting a misleading example.

This example should help distinguish identifying the correct objects from recovering their complete spatial extent.

Use the structural oracle results to assess whether the incomplete coverage is consistent with limitations of the fixed region partition.

Do not attribute incomplete segmentation to structural region discovery unless supported by the available diagnostics.

### Example E — Structural partition limitation

Select the pair with the lowest mean oracle cluster-union IoU across the three conditions.

This example illustrates a case where the fixed DINOv3 partition limits the achievable segmentation quality.

Examine whether the partition mixes foreground and background pixels or combines objects with different attributes.

Do not assume that fragmentation or a large number of clusters necessarily implies a low structural oracle ceiling.

### Example F — False-positive correspondence failure

Identify a pair exhibiting substantial incorrect-object selection by CLAY.

Among pairs with nonempty predictions and at least 25% mean foreground recall, select the pair with the highest mean non-matching-object pixel area divided by ground-truth foreground area.

Use the mean oracle-minus-CLAY IoU gap as the first tie-breaker.

Report:

- Incorrect-object contamination.
- Background contamination.
- Foreground precision and recall.
- Achieved IoU.
- Oracle IoU.
- Whether CLAY improves or degrades performance relative to cosine.

This example should illustrate the remaining limitations of language-conditioned correspondence or region selection.

Do not attribute the failure exclusively to the conditional similarity mechanism, since mixed structural regions and acceptance thresholds may also contribute.

### 5.1. General selection requirements

- Use the complete evaluation dataset.
- Do not select examples from the development set.
- Resolve any remaining ties using the lowest pair identifier.
- Record exact selection metrics and eligibility counts.
- If the same pair satisfies multiple categories, record the overlap rather than silently changing the selection criteria.
- Avoid duplicating identical figure files unnecessarily.
- Do not modify predictions to improve the appearance of selected examples.
- Clearly distinguish deliberately selected success examples from median-performance examples.
- Treat all selection thresholds as retrospective visualization criteria, not experimental optimization objectives.

## 6. Publication-style figures

Generate a separate publication-quality figure for every uniquely selected pair.

These figures are intended for possible inclusion in a short academic research note.

Use:

- A white background.
- Restrained academic styling.
- Readable typography.
- Compact spacing.
- Original RGB images.
- Consistent contour-only delineation.

### 6.1. Visual inputs

At the top of each figure, display:

- Reference image with the annotated reference object delineated.
- Target image.

Label them clearly.

Do not obscure the visual appearance of the reference object.

### 6.2. Instruction-dependent segmentation results

Below the visual inputs, organize results into three rows and three columns.

Rows:

- Same color as the reference.
- Same shape as the reference.
- Same material as the reference.

Columns:

- Ground truth.
- Unconditional cosine.
- CLAY.

Each panel must show the original target image with the corresponding segmentation boundary delineated using the contour-only visualization requirements.

Include foreground IoU below each predicted segmentation.

Do not overcrowd the publication-style figures with additional precision, recall or false-positive metrics. Those values should be available in the accompanying summary document.

The approximate organization should be:

| | Reference image | Target image | |
|---|---|---|---|
| Condition | Ground truth | Cosine | CLAY |
| Same color | Image + contours | Image + contours | Image + contours |
| Same shape | Image + contours | Image + contours | Image + contours |
| Same material | Image + contours | Image + contours | Image + contours |

The visual inputs remain identical across all three conditions.

The figure should communicate that the requested attribute determines which objects should be segmented.

### 6.3. Export requirements

Export each selected publication-style figure as:

- High-resolution PNG.
- PDF.

Use a compact aspect ratio appropriate for inclusion in a one-to-two-page academic research note.

Avoid excessive whitespace, large titles, decorative elements or lengthy annotations.

Verify that the figures remain readable at their intended reduced document size.

## 7. Structural diagnostic figures

For Examples D, E and F, generate additional diagnostic figures showing:

- Annotated reference image.
- Target image.
- DINOv3 region partition.
- Ground-truth segmentation for each condition.
- Unconditional cosine prediction.
- CLAY prediction.
- Oracle cluster-union segmentation, if available.

Use contour-only visualization for all segmentation masks.

Include achieved and oracle IoU values.

If exact oracle masks were not saved, they may be reconstructed only when the existing region partitions, ground-truth masks and original oracle procedure are sufficient to reproduce them exactly.

Verify reconstructed oracle IoU values against the saved oracle results.

If exact reconstruction is not possible, omit the oracle mask panels and report the limitation.

Clearly label oracle segmentation as using ground-truth information for diagnostic evaluation only.

Do not imply that oracle masks are produced by the actual segmentation method during inference.

## 8. Qualitative example summary

Create a Markdown document named:

`qualitative_examples_summary.md`

The document will subsequently be supplied to another model preparing the research note. It should therefore be self-contained and scientifically precise.

### 8.1. Selection methodology

Explain:

- Why IoU alone is insufficient for selecting scientifically informative examples.
- The distinction between incorrect semantic correspondence and incomplete spatial coverage.
- The additional pixel-level and object-level metrics.
- The selection criteria for each example.
- Any fallback rules used.
- Any missing annotations or limitations.

### 8.2. Selected examples

For every selection category, report:

- Category and scientific purpose.
- Selected pair identifier.
- Exact selection criterion.
- Number of eligible pairs.
- Reference object color, shape and material.
- Relevant figure filenames.

Include a per-condition table containing:

- Cosine pixel AP and IoU.
- CLAY pixel AP and IoU.
- Cosine and CLAY precision.
- Cosine and CLAY recall.
- Cosine and CLAY FP/GT ratio.
- Non-matching-object contamination.
- Background contamination.
- Matching-object coverage.
- Oracle IoU.

Also report the corresponding pair-level aggregate metrics.

### 8.3. Qualitative observations

Provide a brief factual description of each selected example.

Identify, where visually supported:

- Correctly selected objects.
- Missed matching objects.
- Incorrectly selected objects.
- Incomplete segmentation.
- Background contamination.
- Structural partition limitations.
- Differences between cosine and CLAY predictions.

Use numerical diagnostics to support the descriptions.

Distinguish observed errors from hypothetical causes.

In particular, high foreground precision does not establish that all matching objects have been identified, and high oracle IoU does not independently distinguish ranking errors from threshold-calibration errors.

### 8.4. Summary comparison

Include a compact comparison table containing all six selection categories, selected pair identifiers and their main aggregate metrics.

Identify which example is most suitable for illustrating the research question in a short academic note.

Prefer a case demonstrating:

- Different correct masks under the three instructions.
- Correct attribute-specific object selection.
- Low incorrect-object contamination.
- Adequate matching-object coverage.
- Improvement over ordinary cosine.

Do not automatically recommend the highest-IoU example.

Clearly state that selected success cases are illustrative examples rather than representative or randomly sampled results.

## 9. Output organization

Create a new `qualitative` directory within the existing Step 04 results directory.

Use the following organization:

```text
qualitative/
    gallery/
        gallery_000_009.png
        ...
        gallery_090_099.png

    selected_examples/
        publication-quality PNG and PDF figures

    structural_diagnostics/
        diagnostic PNG and PDF figures

    episode_diagnostics.csv
    pair_diagnostics.csv
    qualitative_examples_summary.md
```

Use meaningful figure filenames containing the selection category and pair identifier.

Preserve all original Step 04 experimental artifacts.

Create a ZIP archive named:

`step04_qualitative_report.zip`

Include the complete generated qualitative directory in this archive.

Do not include raw embeddings, feature caches, duplicate datasets or unrelated experimental artifacts.

## 10. Validation

Before completing the task, verify that:

- All 100 evaluation pairs appear exactly once in the complete gallery.
- Additional diagnostic metrics are calculated from the original saved predictions.
- Recomputed IoU values agree with the saved evaluation results.
- False-positive decompositions are numerically consistent.
- Object coverage values agree with the original instance annotations.
- Empty predictions are handled correctly.
- All selected examples satisfy their documented selection criteria.
- Any fallback criteria are explicitly reported.
- Contours correspond to the exact original mask boundaries.
- Contours are spatially aligned with the original RGB images.
- Original object colors and material appearances remain unchanged.
- Ground truth and all prediction methods use identical visualization styling.
- No original experimental results have been modified.
- Publication-style figures remain legible at a reduced document size.

If required artifacts are missing, report the limitation and complete the supported parts of the task.

Do not silently reconstruct missing experimental outputs through new model inference.

## 11. Scope and stopping point

This task is limited to visualization and retrospective diagnostic analysis of the completed Step 04 experiment.

Do not:

- Rerun model inference.
- Modify predictions.
- Change segmentation thresholds.
- Change the DINOv3 region partition.
- Introduce post-processing.
- Optimize the method using the additional diagnostic metrics.
- Modify the original experimental protocol.
- Conduct additional experiments.
- Write the research note.

At completion, report:

- Generated files and their locations.
- Selected pair identifiers.
- Eligibility counts for the selection categories.
- Main qualitative observations.
- Validation results.
- Missing artifacts or limitations.

The objective is to communicate the existing experimental evidence accurately, including both successes and failures, rather than make the experimental results appear more favorable.