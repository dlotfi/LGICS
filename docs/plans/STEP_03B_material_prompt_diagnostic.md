# Step 03B — Material prompt-bank diagnostic (B2 only)

## Objective and scope

Determine whether CLAY's weak material correspondence is partly caused by the construction of its textual prompt bank. Compare the original substance-name material bank (B1) against one new appearance-oriented bank (B2), keeping the visual features, dataset, CLAY algorithm and evaluation protocol fixed.

This is a small post-hoc, training-free diagnostic for the research note, not a new method or an independent generalization test. Implement and execute B2 only. Do not implement B3, zero-shot classification (Step 04), dense segmentation, additional backbones or prompt/rank searches.

## 1. Reuse existing inputs

- Use the existing `lgics` environment and validated `datasets/CLEVR/pilot/` dataset. Evaluate the same 100 material episodes and all 723 target candidates (292 positive and 431 negative episode-candidate rows).
- Reuse `results/clip_baseline/features.npz` (823 object embeddings), the baseline scores and metrics, and `results/clay/` (original scores, metrics, subspaces and summary). Preserve `text_conditioning/clay_prompts.json` and all existing artifacts without modification.
- Reuse `similarity/clay.py` and the existing evaluation logic. Use the same frozen CLIP text encoder and tokenizer, `openai/clip-vit-base-patch16` at revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`, CPU, evaluation mode and gradient-free inference. No image re-encoding or dependency upgrades.

## 2. Construct and freeze B2

- Author exactly 100 distinct, short photographic descriptions of observable material and surface appearance. Save the single new bank in `text_conditioning/material_appearance_prompts.json` using the existing prompt format (a `material` list). Keep the original B1 bank intact.
- Cover visually observable properties such as glossiness, reflectivity, specular highlights, matte/diffuse appearance, surface finish, roughness, texture and transparency. Include contrasting degrees or types of each property; avoid overrepresenting one surface family or filling the bank with near-identical paraphrases.
- Use consistent, natural language templates, e.g., “a photo of an object with a glossy surface”, “a photo of an object with a matte surface”, and “a photo of an object with a rough surface”. Focus on appearance rather than chemical composition or lists of named substances. Keep object category, shape, color, size and scene context unspecified.
- Construct a broad bank rather than a CLEVR-specific metal-versus-rubber vocabulary. Do not use instance labels, class frequencies, individual errors or reference-specific attributes to select prompts. The diagnostic is motivated by the observed aggregate material failure; acknowledge this post-hoc choice.
- Inspect the bank once for count, duplicates, coverage and obvious confounds. Record provenance and checksum, then freeze it before the smoke test. Do not revise it in response to results.

## 3. Run the controlled comparison

- Use a small entry point such as `evaluation/evaluate_material_prompt_diagnostic.py`, reusing the existing CLAY and metric functions. Keep output separate under `results/clay_material_diagnostic/` (smoke outputs in `smoke/`). Do not duplicate the CLAY implementation or change existing behavior.
- Encode the new bank with the identical text projection and normalization used in Step 03. Recompute the text mean, centered tangent-space SVD basis and Householder alignment for B2 using the existing algorithm. Reuse the exact normalized visual gallery mean computed from the 723 unique target embeddings in Step 03. The B2 text mean and associated rotation are allowed to change because they are derived from the new bank.
- Retain the requested projection rank of 50 and all other Step 03 settings, including numerical precision and projected cosine similarity. If numerical rank is insufficient, report the truncation as a comparability limitation; do not tune the rank or add prompts to improve performance.
- Score the same reference and candidates for each material episode without reading relevance labels until scoring is complete. Reuse B1's saved scores as the control; no new B1 inference is necessary. Leave the color and shape banks and results unchanged.
- Use the identical Step 02/03 ranking, AP and top-1 conventions: descending raw scores, numeric candidate-ID tie-break, non-interpolated AP grouping equal raw scores, and equal episode weighting. Join outputs by episode ID and target object ID.

## 4. Evaluate and validate

- Smoke test the first four sorted pair IDs (four material episodes) using the frozen B2 bank and full original gallery mean. Check text feature normalization, numerical rank, orthogonality, mean alignment, finite nondegenerate projections and finite cosine scores. Reuse existing validation utilities.
- Run all 100 material episodes. Verify exactly 723 score rows, matching candidate IDs and evaluation relevance labels, no omitted episodes, and independent metric reconstruction from the saved scores. Verify original prompt bank, dataset and Step 02/03 artifacts remain unchanged by checksum.
- Report material mAP and top-1 hit rate for random ranking, ordinary cosine, original CLAY (B1) and appearance-oriented CLAY (B2). Existing controls are random mAP 55.84% / top-1 39.17%; cosine 57.54% / 43%; B1 57.62% / 44%. Use full-precision values from saved outputs or episode counts for calculations.
- Report B2-minus-B1 changes in percentage points, paired AP improvement/tie/decline counts and a 95% paired bootstrap confidence interval for the mean AP change (10,000 resamples of the 100 pairs, seed 42). No arbitrary performance threshold and no tuning. Improvement is not an acceptance criterion.
- Produce a compact preview of the same four pairs with contour-only reference masks, numbered target candidates, and B1 versus B2 rankings and relevant objects. Do not change the visual appearance of the reference with filled overlays.

## 5. Deliverables and stopping point

Under `results/clay_material_diagnostic/`, save:

- `condition_subspace.npz` — B2 text features, basis, means, singular values, alignment parameters and fingerprints.
- `candidate_scores.csv` and `episode_metrics.csv` — B2 scores and matched B1/cosine metrics with paired differences.
- `summary.json` — settings, prompt provenance and checksum, controls, B2 results, paired analysis and validation status.
- `preview.png` — qualitative comparison.

Keep generated artifacts ignored by Git. Retain the new prompt JSON with source code. Add only a short README entry with execution commands and output paths, following the existing project structure.

Report results regardless of outcome, commands, validation status, deviations and artifact paths. If B2 clearly improves over B1, this supports prompt-bank construction as a contributing limitation on this pilot; it does not prove that appearance prompts generalize better or isolate which particular textual factor caused the improvement. If B2 fails, do not conclude that material information is absent from CLIP. These are oracle-assisted region rankings, not segmentation results.

Stop after B2 and await review. Do not automatically proceed to B3, generate another bank or implement Step 04.
