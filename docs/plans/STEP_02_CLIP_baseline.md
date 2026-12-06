# Step 02 — Frozen CLIP features and visual-only similarity baseline

## Objective

Establish the visual-only baseline for our language-guided visual in-context segmentation pilot. Measure how well ordinary cosine similarity between frozen CLIP object embeddings retrieves the correct target regions for color, shape and material matching.

This step establishes the reference against which we will evaluate language-conditioned similarity later. It is an oracle-assisted region correspondence experiment, not end-to-end segmentation. The goal is preliminary evidence for a short research note.

**Instructions to Codex:** Implement, execute and validate only this step. Write the necessary code yourself. Keep the implementation minimal, follow existing repository conventions, and stop after reporting the baseline results.

## 1. Reuse the prepared dataset

- Use the existing validated dataset in `datasets/CLEVR/pilot/`, particularly `scenes.jsonl`, `episodes.jsonl`, RGB images and instance-ID masks.
- Read the actual manifests and reuse their existing schema. Check the Step 01 validation summary before starting. The expected dataset contains 100 reference–target pairs and 300 episodes, 100 per condition.
- Do not convert the TFRecord again, resample pairs, change instructions, filter candidates, or modify any Step 01 outputs.
- Extract features only for the selected reference object and all target candidate objects of each pair. The three episodes of a pair must use the same reference and target objects.

## 2. Extract frozen CLIP object embeddings

- Use pretrained CLIP ViT-B/16 (`openai/clip-vit-base-patch16`), with its matching image processor. Use the existing `lgics` environment where practical. Add only the required dependencies, avoiding unrelated upgrades. Use GPU if available, otherwise CPU.
- Use the image embeddings after CLIP's visual projection into the shared image–text space, not unprojected vision-transformer hidden states. This is necessary for the later CLAY experiment. Use evaluation mode with gradients disabled; no training or fine-tuning.
- Construct one masked RGB crop per required object from the original image and its instance mask. Use the mask's tight bounding box, replace non-object pixels with a fixed neutral gray (RGB 128, 128, 128), and pad to a square with the same gray without distorting aspect ratio. Apply the checkpoint's standard preprocessing. Use exactly the same procedure for reference and target objects, including small candidates. Do not draw outlines or labels into the model inputs.
- Extract features in batches. L2-normalize the projected embeddings in float32 and cache them once, indexed by scene ID and object ID. Store a simple feature array and corresponding ID index. Record the model ID, resolved checkpoint revision, preprocessing, embedding dimension and software versions so the same features can be reused in Step 03.
- Inspect a few masked crops before running the full extraction. Do not save all crops separately unless needed for debugging.

**Prevent information leakage:** Feature extraction and scoring may use RGB pixels, the designated reference object ID and instance masks identifying the candidate regions. Do not use any attribute values, positive object IDs, ground-truth union masks, or label-derived candidate selection. Ground-truth target instance masks are deliberately available to isolate correspondence from segmentation quality. The baseline must not use text instructions for scoring.

## 3. Evaluate ordinary cosine similarity

- For each pair, compute the cosine similarity between its reference embedding and every target candidate embedding. Rank candidates by decreasing similarity. Use a deterministic candidate-ID tie-break for displaying ranks and selecting top-1.
- Reuse the exact same scores for all three episodes of a pair. Only the ground-truth positive labels change across conditions. This is the intended behavior of an unconditional visual baseline.
- Use the episode's positive object IDs only during evaluation, after scoring. Include all visible candidates as specified by Step 01; do not remove hard negatives or small objects.
- Primary metric: calculate Average Precision (AP) per episode from the raw similarity scores and binary relevance labels, using the standard non-interpolated AP definition (e.g. scikit-learn average precision, which groups tied scores). Report mean AP across episodes for each condition and overall. Weight episodes equally, not objects or pixels.
- Secondary metric: report top-1 hit rate (fraction of episodes where the highest-ranked candidate is a positive) for each condition and overall. Also report candidate counts and positive prevalence per condition for context.
- Save every candidate's similarity, rank and evaluation label, along with episode/pair IDs, condition and object IDs, for a paired comparison later. Do not use the true number of positives to choose predicted objects, tune thresholds, or create segmentation predictions.
- Do not treat the absence of instruction-dependent ranking changes as a discovered failure: it is guaranteed by the baseline design. The meaningful result is how its fixed ranking performs under the different ground truths.

## 4. Execute and validate

Use two small, purpose-specific Python files:

- `feature_extraction/extract_clip_features.py`: load the prepared dataset, construct masked crops, extract normalized CLIP embeddings and save the reusable feature cache.
- `evaluation/evaluate_cosine_baseline.py`: load the feature cache and existing episode manifest, compute cosine scores and metrics, validate results and generate the qualitative preview.

Keep the existing `data_preparation/prepare_clevr.py` unchanged. Do not create a generic `scripts/` directory, duplicate existing functionality or introduce unnecessary abstractions. Allow the relevant dataset path, output path, batch size and device to be configured. Save all Step 02 outputs in `results/clip_baseline/`, separately from Step 01, and keep generated artifacts out of version control.

Run feature extraction first, then baseline evaluation using the saved cache.

1. Run a smoke test on four complete pairs, including all three conditions. Inspect the crops and verify feature extraction and ranking.
2. Run the full 100-pair evaluation. Confirm all 300 episodes were evaluated with no skipped candidates or missing features.
3. Check that the embeddings have consistent dimensions, finite values and unit norms within numerical tolerance; check that cosine scores are finite and within the expected range. Confirm the same object has the same cached embedding wherever reused.
4. Check that each pair's three episodes have identical candidate IDs, scores and ranks, and that evaluation labels agree with the Step 01 manifest. Verify the AP calculation against a small known ranking and ensure metric values lie between 0 and 1.
5. Produce one compact qualitative figure for four fixed, reproducibly selected pairs. Show the marked reference, target scene/candidate IDs, candidate scores or ranks, and the three condition-specific positive sets (clearly identified as ground truth, not predictions). Show enough information to inspect which distractors are ranked highly.

## 5. Outputs and stopping point

Save the following files under `results/clip_baseline/`.

| Output | Contents |
| --- | --- |
| `features.npz` (or equivalent array plus ID index) | Cached normalized projected embeddings and stable object identifiers |
| `candidate_scores.csv` | Per-episode candidate scores, ranks and evaluation labels |
| `episode_metrics.csv` | AP and top-1 hit for each episode |
| `summary.json` | Model/preprocessing configuration, dataset counts, per-condition and overall metrics, validation status |
| `preview.png` | Qualitative inspection of four pairs |

Report the actual commands executed, environment/model details, number of unique object embeddings, evaluation counts, per-condition and overall mAP and top-1 hit rate, any blockers or deviations, and paths to the saved outputs. Report results even if they are poor; do not change the setup to improve the scores.

**Definition of done:** A validated reusable feature cache and a visual-only cosine baseline on all 300 fixed episodes.

Stop here. Do not implement CLAY, text projections, additional backbones, SAM, DINOv3, INSID3, dense matching, segmentation evaluation or training. Wait for the next step.

## References and scope

- [CLIP ViT-B/16 checkpoint](https://huggingface.co/openai/clip-vit-base-patch16)
- [CLAY paper](https://arxiv.org/abs/2604.11539) and [official implementation](https://github.com/kaist-ami/CLAY), for the later comparison only.

The chosen crop representation is a pilot design decision, not a claim that CLAY or INSID3 uses this exact procedure. Keep it unchanged in the later conditional comparison. Results apply only to this custom CLEVR subset with oracle object regions; they cannot establish full segmentation performance or novelty.
