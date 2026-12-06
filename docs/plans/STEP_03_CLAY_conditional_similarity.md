# Step 03 — CLAY-based language-conditioned visual similarity

## Objective and scope

Determine whether CLAY improves attribute-specific object correspondence over the fixed CLIP cosine baseline when the reference object and target candidates remain unchanged and only the requested attribute changes.

This is a small, training-free, oracle-assisted region-ranking experiment for the research note, not end-to-end segmentation or a novel method. Implement and execute only this step. Do not modify the validated CLEVR pilot, Step 01 preparation code, Step 02 preprocessing, embeddings or results. Do not introduce DINOv3, INSID3, SAM, training, additional datasets or hyperparameter searches.

## 1. Inputs and environment

- Reuse the existing `lgics` environment, `datasets/CLEVR/pilot/` manifests and `results/clip_baseline/features.npz`, `candidate_scores.csv`, `episode_metrics.csv` and `summary.json`.
- Use exactly the existing 100 pairs, 300 episodes, 823 cached object embeddings (100 references, 723 target candidates), and 2,169 episode-candidate rows. Join by stable IDs rather than assuming row order.
- Reuse the same frozen CLIP ViT-B/16 checkpoint and revision recorded in Step 02 (`openai/clip-vit-base-patch16`, `57c216476eefef5ab752ec549e440a49ae4ae5f3`, subject to checking the cache metadata). Load its projected text encoder and matching tokenizer; verify their compatibility with the 512-dimensional image embeddings. No image re-encoding. Use eval mode and gradient-free inference. Reuse the installed dependencies and device convention; CPU is sufficient for the small similarity computation.
- Consult [CLAY v2, Section 3.2 and Appendices A and C.2](https://arxiv.org/html/2604.11539v2) and the [official implementation](https://github.com/kaist-ami/CLAY), particularly `main.py` and its utility functions. Record the upstream commit used. Adapt the core similarity computation, not the entire retrieval repository or its datasets.

## 2. Prepare fixed condition text banks

- Save three condition-specific lists in `text_conditioning/clay_prompts.json`: color, shape and material. Each bank describes diverse possible values and variations of that attribute, not the value of the marked reference object.
- Inspect the official CLAY prompt lists first. Reuse suitable color and shape lists if available. Use a genuine material-focused list, not a texture list mislabeled as material. Where a suitable list is unavailable, generate approximately 100 diverse short photographic descriptions per condition once, following CLAY's text-prompt approach (e.g., “a photo of a red object”, “a photo of a cylindrical object”, “a photo of a rubber object”). Cover generic attribute values, keep unrelated attributes unspecified, and avoid excessive paraphrase duplication or other confounds. Codex may author the lists directly; no paid API or external LLM integration is required.
- Freeze and save the exact prompt lists before evaluating any results. Record their source and counts. This is a prompt-bank adaptation if the supplied lists differ from the authors' originals; state that explicitly. Do not select prompts based on pilot performance, actual instance labels or observed class frequencies. No episode-specific attribute descriptions or ground-truth values may enter the scoring process.
- Encode the lists once using the matching CLIP text projection, normalize the embeddings and retain them for reproducibility. The fixed episode instruction selects one of the three banks; arbitrary instruction understanding is not being tested.

## 3. Implement CLAY conditional similarity

Place the core implementation in `similarity/clay.py` and the experiment entry point in `evaluation/evaluate_clay.py`. Reuse Step 02 metric and manifest-loading logic where practical without restructuring existing code. Keep the implementation small.

Follow the authors' symmetric formulation, including the manifold operations rather than substituting ordinary Euclidean projection:

1. For each bank, compute the normalized mean text embedding and map the normalized text features to its hyperspherical tangent space using the logarithm map.
2. Center these tangent-space text vectors before SVD, as in the released `main.py`. Use the paper's rank of 50 (top right singular vectors) for the condition-specific orthogonal projection. Record the numerical rank and singular values; if fewer than 50 meaningful directions exist, truncate to the available numerical rank and report the deviation. Do not tune rank on the evaluation labels.
3. Estimate one normalized mean visual direction from the 723 unique target candidate embeddings in the full pilot gallery, excluding the 100 reference embeddings. This uses only unlabeled gallery features, following CLAY's database-mean alignment. Freeze this mean for all conditions and for both smoke and full evaluation. This is an explicitly transductive gallery-level choice, not independent per-image inference.
4. For each condition, construct the authors' two Householder transformations to align the gallery visual mean with the text mean. Apply the same orthogonal rotation, logarithm map at the text mean, and condition-specific projection to both reference and target features. Use cosine similarity after projection (normalize again). Handle numerical edge cases carefully and fail visibly on nonfinite or degenerate projected vectors rather than silently dropping candidates or substituting baseline scores.
5. Cache the three text subspaces and associated alignment parameters in `results/clay/condition_subspaces.npz` with sufficient metadata to reproduce them. Score only the original candidate objects for each pair under the requested condition. Do not read attribute codes or positive IDs until scoring is complete.

## 4. Evaluate and compare

- Match the Step 02 evaluation exactly: descending raw similarity, ascending numeric candidate ID for ties, non-interpolated AP grouping equal raw scores, top-1 hit rate, equal weight per episode. Report per-condition and overall results.
- Join the CLAY and Step 02 episode metrics by episode ID. Report absolute mAP and top-1 changes in percentage points, including per-condition counts of AP improvements, ties and declines. Retain all episodes regardless of outcome.
- As a minimal instruction-dependence check, reuse the three already computed rankings for each pair to evaluate the correct condition against the mean AP under the two incorrect condition rankings (using the same ground truth for all three). Report the correct-minus-wrong AP gap per condition and overall, and the number of pairs where the top-ranked object changes with the instruction. This needs no additional model inference or tuning. A changed ranking alone is not evidence of correct conditioning.
- Include the existing expected random-ranking results as context (mAP: color 42.35%, shape 50.00%, material 55.84%, overall 49.40%; recompute from candidate/positive counts if necessary). The primary comparison remains the frozen cosine baseline on identical episodes.

## 5. Execution and validation

- Smoke test the same first four sorted pair IDs used in Step 02 (12 episodes). Verify matching checkpoint metadata and finite normalized text embeddings, valid projector dimensions, symmetry/idempotence, orthogonal rotation and alignment of the two means, tangent-space orthogonality, and finite cosine scores in the expected range. Confirm the rank and AP tie behavior agree with Step 02.
- Run all 300 episodes with the same frozen banks and gallery mean. Validate all 2,169 rows, candidate IDs, relevance labels and episode coverage against Step 02. Independently recompute episode AP/top-1 from the saved scores. Check that projecting and comparing in the reduced orthonormal basis agrees with full projected-space cosine on a small sample. Do not require improvement as a validation criterion.
- Create a compact qualitative comparison for the same four pairs: original reference with a contour-only mask, numbered target candidates, and cosine versus CLAY rankings for each condition with correct candidates indicated. Do not alter the apparent reference color with a filled overlay.

## 6. Deliverables and stopping point

Keep generated artifacts under `results/clay/` (smoke outputs in `results/clay/smoke/`) and ignored by Git, while retaining the fixed prompt JSON with the source code. Produce:

- `condition_subspaces.npz` — text features, condition bases, means and alignment parameters.
- `candidate_scores.csv` — compatible with Step 02, including conditional raw scores, ranks and evaluation relevance.
- `episode_metrics.csv` — CLAY and matched baseline AP/top-1, with differences.
- `summary.json` — per-condition/overall metrics, baseline comparison, instruction-dependence check, prompt provenance, checkpoint, gallery-mean convention, ranks, settings and validation status.
- `preview.png` — qualitative comparison.

Report executed commands, validation, measured results, any deviations, and artifact paths. In particular, report material results even if they do not improve. Do not infer that a failed projection proves the underlying encoder lacks material information. These are controlled synthetic region-ranking results with supplied ground-truth masks, not segmentation accuracy. Stop after Step 03 and await review before planning any further experiment.
