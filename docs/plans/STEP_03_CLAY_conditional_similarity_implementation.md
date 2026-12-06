# Step 03 implementation — CLAY conditional similarity

This experiment is a CLAY prompt-bank adaptation with training-free, transductive gallery-level alignment. It compares three condition-dependent region rankings with the frozen CLIP cosine rankings for the same 300 CLEVR episodes.

## Frozen inputs and prompts

- Use the 100 reference vectors and 723 unique target vectors cached by Step 02. Reuse the pinned CLIP ViT-B/16 checkpoint and its tokenizer from `checkpoints/`. Encode text on CPU in evaluation mode with parameters frozen and gradients disabled.
- Freeze 100 short generic photographic descriptions per condition in [clay_prompts.json](../../text_conditioning/clay_prompts.json) before scoring. The lists vary the requested attribute and leave unrelated attributes unspecified. They were authored independently of pilot annotations, class frequencies, and baseline performance. The upstream release supplies action, location, and mood examples. The three banks for this pilot are authored adaptations. [Released prompt registry](https://github.com/kaist-ami/CLAY/blob/a3f1890c115ba2caf0221456ae781bcf06a817ab/src/utils.py)
- Verify that the normalized 512-dimensional text projection matches the model and revision recorded in the image cache. Each episode's fixed condition selects a bank.

## Geometry and scoring

- Follow the symmetric method in CLAY v2 and the release at commit `a3f1890c115ba2caf0221456ae781bcf06a817ab`. Map normalized text features into the tangent space at their normalized mean. Center the text tangents before SVD, as the released `main.py` does. The equations and algorithm in v2 apply SVD directly to the log-mapped vectors and do not show that centering step. The release's helper defaults to rank 30, and its experiment entry point explicitly passes 50, consistent with Appendix C.2. [Paper](https://arxiv.org/html/2604.11539v2#A) · [Released experiment](https://github.com/kaist-ami/CLAY/blob/a3f1890c115ba2caf0221456ae781bcf06a817ab/main.py)
- Use the first 50 right singular vectors, bounded by numerical rank. Compute one normalized mean over the 723 unique unlabeled gallery objects. Apply the two Householder reflections, spherical logarithm, projection, and normalization to both query and candidate features. The pilot uses float64 for geometry and an `atan2` angle for stability. The released utility clamps the dot product before taking `acos`. Reduced orthonormal coordinates give the same cosine as the full projected vectors. [Released utility functions](https://github.com/kaist-ami/CLAY/blob/a3f1890c115ba2caf0221456ae781bcf06a817ab/src/utils.py)
- Write normalized text embeddings, bases, singular values, means, reflection vectors, and input fingerprints to `results/clay/condition_subspaces.npz`. Share this cache and the full gallery mean between smoke and full runs. Compute every requested ranking before accessing relevance labels.

## Evaluation and validation

- Join the saved Step 02 candidates and episode metrics by their stable IDs. Use Step 02's tie grouping, numeric candidate-ID tie-break, and equal episode weighting. Report mAP and top-1 changes in percentage points, episode AP improvements/ties/declines, correct-condition versus wrong-condition AP, changed top candidates, and the analytical expected random mAP from episode counts.
- Run the first four sorted pairs, then all 100. Validate unit text embeddings, the projector, the rotation, alignment of the means, tangent orthogonality, and agreement between reduced and full projected cosine. Check the original candidate and relevance sets and recompute AP and top-1 from the saved scores. Verify output coverage and inspect the four-pair contour-only comparison.
- Save candidate scores, episode metrics, summary, and preview under `results/clay/`, with smoke reports under `results/clay/smoke/`. Use the commands in the [README](../../README.md#step-03--run-clay-conditional-similarity). Report all outcomes using the frozen banks and settings, then stop after Step 03.
