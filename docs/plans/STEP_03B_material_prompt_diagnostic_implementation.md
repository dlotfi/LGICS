# Step 03B implementation — Material prompt-bank diagnostic

## Frozen inputs and prompt bank

- Compare the saved Step 03 substance-name bank, B1, with one new appearance-oriented bank, B2. The diagnostic is post-hoc and uses the same fixed 100 material episodes and 823 cached image embeddings.
- Freeze exactly 100 unique photographic surface-appearance descriptions in `text_conditioning/material_appearance_prompts.json` before scoring. Cover reflection, gloss, finish, highlights, surface detail, texture, and light transmission while leaving object category, shape, color, size, and scene unspecified. Record the SHA-256 checksum and prompt provenance in the summary.
- Use the same frozen CLIP text encoder and tokenizer on CPU in evaluation mode with gradients disabled. Reuse Step 03's exact gallery mean, centered tangent-space SVD, rank 50, float64 geometry, Householder alignment, and projected cosine scoring.

## Evaluation and outputs

- Score all candidates before accessing relevance labels. Reuse the saved B1 and cosine scores and metrics, joining by episode and target object IDs. Apply the existing non-interpolated AP and numeric-ID top-1 tie-break.
- Save `condition_subspace.npz`, `candidate_scores.csv`, `episode_metrics.csv`, `summary.json`, and `preview.png` under `results/clay_material_diagnostic/`. The subspace cache includes text features, means, basis, singular values, reflection parameters, and input fingerprints.
- Report random, cosine, B1, and B2 mAP and top-1, paired AP changes and improvement/tie/decline counts. Use 10,000 paired bootstrap resamples with seed 42 and percentile endpoints for the 95% confidence interval.

## Validation and execution

- Smoke test the first four sorted pairs, then run all 100. Validate text norms, numerical rank, orthogonality, alignment, finite scores, and exact candidate and relevance coverage. Independently reconstruct AP and top-1 from the saved scores. Confirm 723 score rows with 292 positives and 431 negatives.
- Inspect the four-pair contour-only preview and verify its reference pixels. Check that the input dataset, original prompt bank, and Step 02/03 artifacts retain their checksums. Document commands and report results regardless of performance.
