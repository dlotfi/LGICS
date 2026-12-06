# Frozen CLIP cosine baseline implementation plan

## Setup and inputs

- Use the validated Step 01 pilot in `datasets/CLEVR/pilot/`. The manifests define 100 reference–target pairs, 300 episodes, and 823 unique objects to embed. Use the first four sorted pair IDs for the smoke test and qualitative preview.
- Install PyTorch 2.14.1 from the CUDA 12.6 wheel index and Transformers 4.57.6 in the existing `lgics` Conda environment. Preserve existing package versions and run `pip check`. Use physical GPU 1 for extraction, with CPU fallback when CUDA is unavailable.
- Pin `openai/clip-vit-base-patch16` to revision `57c216476eefef5ab752ec549e440a49ae4ae5f3` for both model and image processor. Use `checkpoints/` as the project-local Hugging Face cache. Load the published weights in weights-only mode and verify that the vision encoder and projection weights loaded. [Pinned checkpoint](https://huggingface.co/openai/clip-vit-base-patch16/tree/57c216476eefef5ab752ec549e440a49ae4ae5f3)

## Feature extraction

- In [extract_clip_features.py](../../feature_extraction/extract_clip_features.py), expose dataset path, output path, pair limit, batch size, device, and a smoke crop preview flag. Use a default batch size of 32 and select CUDA when available.
- Use only scene paths, reference and candidate IDs, RGB pixels, and instance masks. Derive a tight crop from each requested instance mask, replace non-object pixels with RGB 128, and center-pad to a square with the same gray. Apply the checkpoint image processor.
- Extract each required object once in evaluation mode with gradients disabled. L2-normalize the 512-dimensional projected image embeddings in float32. Store the matrix and aligned scene/object IDs in `features.npz` along with checkpoint, preprocessing, device, and software metadata.

## Evaluation and validation

- In [evaluate_cosine_baseline.py](../../evaluation/evaluate_cosine_baseline.py), load the cache and score each pair once using dot products of normalized embeddings. Reuse that ranking for its color, shape, and material episodes. Rank by descending cosine score and then ascending numeric candidate ID. Apply positive labels after scoring.
- Compute non-interpolated AP with equal raw scores grouped at the same threshold. Average AP and top-1 hits with equal weight per episode. Report per-condition and overall metrics, candidate counts, and positive prevalence.
- Write `candidate_scores.csv`, `episode_metrics.csv`, `summary.json`, and `preview.png` alongside `features.npz` under `results/clip_baseline/`. Show the marked reference, numbered targets, their rankings and scores, and the three ground-truth positive sets on the four-pair preview.
- Run the smoke test in `results/clip_baseline/smoke/`, inspect the crop sheet, and confirm 38 embeddings and 12 episodes. Check AP on a known tied ranking and check the candidate-ID tie-break for top-1. Run the full extraction and evaluation and require 823 finite unit-norm embeddings, 300 episodes, and 2,169 candidate-score rows. Verify finite cosine values, identical ranks and scores across each pair's three conditions, and labels matching the manifest.
- Inspect the final preview and report commands, software and checkpoint details, measured metrics, validation status, and paths. End after the frozen visual baseline.
