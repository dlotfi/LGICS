# Language Guided In-Context Segmentation

This pilot measures whether language can change which visual attributes determine object correspondence. Step 01 builds a fixed CLEVR pilot with oracle instance masks. Step 02 measures a frozen CLIP visual-only baseline on those same pairs. Step 03 compares that baseline with CLAY conditional similarity.

Run the commands from the repository root in an existing `lgics` Conda environment with Python 3.12. The input data, generated results, and pretrained checkpoints are stored under the Git-ignored `datasets/`, `results/`, and `checkpoints/` directories.

## Step 01 — Prepare CLEVR with masks

[Step specification](docs/plans/STEP_01_CLEVR_dataset_preparation.md) · [Implementation plan](docs/plans/STEP_01_CLEVR_dataset_preparation_implementation.md)

The original run used the archive downloaded with Google Cloud CLI. Run this download only if `datasets/CLEVR/clevr_with_masks_train.tfrecords` is missing. [Dataset documentation](https://github.com/google-deepmind/multi_object_datasets#clevr-with-masks) · [gcloud storage cp reference](https://docs.cloud.google.com/sdk/gcloud/reference/storage/cp)

```bash
mkdir -p datasets/CLEVR
(
  cd datasets/CLEVR
  gcloud storage cp gs://multi-object-datasets/clevr_with_masks/clevr_with_masks_train.tfrecords .
)
```

Step 01 used these three CPU dependencies. The root requirements file also includes the Step 02 dependencies.

```bash
conda run -n lgics --no-capture-output python -m pip install numpy==2.5.5 Pillow==13.0.0 tfrecord==1.14.7
conda run -n lgics python -m pip check
```

Run and repeat the four-pair smoke test, compare the manifests, then prepare the full pilot. The preparation script requires a fresh output directory for each run.

```bash
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python data_preparation/prepare_clevr.py \
  --limit 64 --pairs 4 --output datasets/CLEVR/pilot-smoke
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python data_preparation/prepare_clevr.py \
  --limit 64 --pairs 4 --output datasets/CLEVR/pilot-smoke-repeat
cmp datasets/CLEVR/pilot-smoke/scenes.jsonl datasets/CLEVR/pilot-smoke-repeat/scenes.jsonl
cmp datasets/CLEVR/pilot-smoke/episodes.jsonl datasets/CLEVR/pilot-smoke-repeat/episodes.jsonl
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python data_preparation/prepare_clevr.py
```

The full run yielded 2,000 scenes, 13,054 visible objects, 100 pairs, and 300 episodes under `datasets/CLEVR/pilot/`.

## Step 02 — Run the frozen CLIP cosine baseline

[Step specification](docs/plans/STEP_02_CLIP_baseline.md) · [Implementation plan](docs/plans/STEP_02_CLIP_baseline_implementation.md)

Install the CUDA 12.6 PyTorch wheel used for the baseline before installing the remaining requirements. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/)

```bash
conda run -n lgics --no-capture-output python -m pip install 'torch==2.14.1+cu126' \
  --index-url https://download.pytorch.org/whl/cu126
conda run -n lgics --no-capture-output python -m pip install -r requirements.txt
conda run -n lgics python -m pip check
```

The original run fetched the pinned checkpoint using `hf_hub_download` from the existing `ics` environment into the shared Hugging Face cache. The equivalent command below uses `lgics` and places the same three files under the project's `checkpoints/` directory. The extractor also downloads these files there automatically when run online with an empty cache. [Pinned CLIP ViT-B/16 checkpoint](https://huggingface.co/openai/clip-vit-base-patch16/tree/57c216476eefef5ab752ec549e440a49ae4ae5f3)

```bash
conda run -n lgics --no-capture-output python - <<'PY'
from huggingface_hub import hf_hub_download
from feature_extraction.extract_clip_features import CHECKPOINTS, MODEL_ID, REVISION

for filename in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
    print(hf_hub_download(MODEL_ID, filename, revision=REVISION, cache_dir=CHECKPOINTS, token=False))
PY
```

Run the smoke test, inspect its crop sheet, then run the full baseline. The extraction commands use physical GPU 1 and read from the populated checkpoint cache in offline mode.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 \
  conda run -n lgics --no-capture-output python -m feature_extraction.extract_clip_features \
  --output results/clip_baseline/smoke --pair-limit 4 --preview-crops
conda run -n lgics --no-capture-output python -m evaluation.evaluate_cosine_baseline \
  --output results/clip_baseline/smoke --pair-limit 4

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 \
  conda run -n lgics --no-capture-output python -m feature_extraction.extract_clip_features
conda run -n lgics --no-capture-output python -m evaluation.evaluate_cosine_baseline
```

The full run cached 823 embeddings and scored 2,169 candidates across 300 episodes. Overall mAP was 0.5873 and top-1 hit rate was 46.3%. See `results/clip_baseline/` for the feature cache, score tables, summary, and qualitative preview.

## Step 03 — Run CLAY conditional similarity

[Step specification](docs/plans/STEP_03_CLAY_conditional_similarity.md) · [Implementation plan](docs/plans/STEP_03_CLAY_conditional_similarity_implementation.md)

Step 03 is a CLAY prompt-bank adaptation with training-free, transductive gallery-level alignment. It uses the frozen Step 02 image features and one visual mean from all 723 target candidates. It centers the text tangents before SVD, as in the released code. See the implementation plan for the differences from the paper.

Populate the existing checkpoint cache with the tokenizer files for the Step 02 revision. This command needs network access when those files are absent.

```bash
conda run -n lgics --no-capture-output python -B - <<'PY'
from huggingface_hub import hf_hub_download
from feature_extraction.extract_clip_features import CHECKPOINTS, MODEL_ID, REVISION

for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    print(hf_hub_download(MODEL_ID, name, revision=REVISION, cache_dir=CHECKPOINTS, token=False))
PY
```

Run the four-pair smoke test, then score the full pilot. Both runs use the same fixed [prompt banks](text_conditioning/clay_prompts.json), gallery mean, and `results/clay/condition_subspaces.npz` cache.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  conda run -n lgics --no-capture-output python -B -m evaluation.evaluate_clay --smoke
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  conda run -n lgics --no-capture-output python -B -m evaluation.evaluate_clay
```

The score and metric tables, summary, and qualitative comparison are in `results/clay/`. Smoke reports are in `results/clay/smoke/`.

The full run validated 300 episodes and 2,169 candidate scores. All three text subspaces retained 50 directions.

| Condition | CLIP mAP | CLAY mAP | CLIP top-1 | CLAY top-1 | Correct-minus-wrong AP |
|---|---:|---:|---:|---:|---:|
| Color | 52.18% | 82.70% | 34.00% | 77.00% | +38.55 pp |
| Shape | 66.47% | 93.29% | 62.00% | 93.00% | +27.95 pp |
| Material | 57.54% | 57.62% | 43.00% | 44.00% | +6.97 pp |
| Overall | 58.73% | 77.87% | 46.33% | 71.33% | +24.49 pp |

The top-ranked object changed across conditions in 82 of 100 pairs. Material mAP moved by +0.08 percentage points over the cosine baseline.

## Step 03B — Material prompt-bank diagnostic

This post-hoc diagnostic compares the fixed Step 03 substance-name prompts with a single frozen bank of surface-appearance prompts. It reuses the saved visual embeddings and full-gallery mean. The [specification](docs/plans/STEP_03B_material_prompt_diagnostic.md) and [implementation plan](docs/plans/STEP_03B_material_prompt_diagnostic_implementation.md) describe the comparison.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  conda run -n lgics --no-capture-output python -B -m evaluation.evaluate_material_prompt_diagnostic --smoke
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  conda run -n lgics --no-capture-output python -B -m evaluation.evaluate_material_prompt_diagnostic
```

Outputs are saved in `results/clay_material_diagnostic/`, with smoke reports in its `smoke/` directory.

## Step 04 — Conditional segmentation

Use the [specification](docs/plans/STEP_04_conditional_in_context_segmentation.md) and [implementation plan](docs/plans/STEP_04_conditional_in_context_segmentation_implementation.md) for the frozen comparison. The run uses the official DINOv3 ViT-L/16 checkpoint supplied in `checkpoints/dinov3_vit16/`.

```bash
git clone https://github.com/visinf/INSID3.git external/insid3
git -C external/insid3 checkout 0c165a10cf52ab91f335883d06260de86854adbe
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
conda run -n lgics --no-capture-output python -m pip install 'torchvision==0.29.1+cu126' \
  --index-url https://download.pytorch.org/whl/cu126
conda run -n lgics --no-capture-output python -m pip install 'scikit-learn==1.8.0'
conda run -n lgics python -m pip check
```

```bash
conda run -n lgics --no-capture-output python -B -m data_preparation.prepare_segmentation_dev
conda run -n lgics --no-capture-output python -B -m data_preparation.segmentation_inputs
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
for split in smoke dev; do
  CUDA_VISIBLE_DEVICES=1 conda run -n lgics --no-capture-output python -B \
    -m region_discovery.discover_dinov3_clusters --split "$split"
  CUDA_VISIBLE_DEVICES=1 conda run -n lgics --no-capture-output python -B \
    -m feature_extraction.extract_cluster_clip_features --split "$split"
  CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B \
    -m evaluation.evaluate_conditional_segmentation score --split "$split"
done
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B \
  -m evaluation.evaluate_conditional_segmentation calibrate
for stage in predict report; do
  CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B \
    -m evaluation.evaluate_conditional_segmentation "$stage" --split dev
done
CUDA_VISIBLE_DEVICES=1 conda run -n lgics --no-capture-output python -B \
  -m region_discovery.discover_dinov3_clusters --split evaluation
CUDA_VISIBLE_DEVICES=1 conda run -n lgics --no-capture-output python -B \
  -m feature_extraction.extract_cluster_clip_features --split evaluation
for stage in score predict report; do
  CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B \
    -m evaluation.evaluate_conditional_segmentation "$stage" --split evaluation
done
```

Artifacts are in `results/conditional_segmentation/`. The `report.zip` contains the summary, metrics, cluster scores, thresholds and preview. The split directories hold the full feature caches, partitions and prediction masks.

Development selected thresholds of 0.88 for cosine and 0.32 for CLAY. On the 300 evaluation episodes, mean pixel AP was 22.89% for cosine and 52.56% for CLAY. The paired gain was 29.68 percentage points with a 95% bootstrap interval of 26.65 to 32.71 points. Evaluation foreground IoU was 8.48% for cosine and 33.54% for CLAY, with an oracle cluster-union IoU ceiling of 65.86%.

### Step 04 — Qualitative gallery and diagnostics

Generate the [retrospective qualitative report](docs/plans/STEP_04_qualitative_visualization.md) from the saved evaluation masks, metrics and region partitions:

```bash
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B -m visualization.step04_qualitative
```

The command writes the contour-only gallery, selected figures, per-episode and per-pair diagnostic tables, and summary under `results/conditional_segmentation/qualitative/`, and packages them in `results/conditional_segmentation/step04_qualitative_report.zip`. It does not run model inference or alter the saved predictions.

## Step 05 — Instruction switching

The [Step 05 specification](docs/plans/STEP_05_instruction_switching_analysis.md) evaluates cluster ranking, selection, and directional switching on the saved Step 04 partitions, scores, and thresholds. The smoke run uses the first four evaluation pairs with scores from the full evaluation gallery.

```bash
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B \
  -m evaluation.evaluate_instruction_switching --smoke
CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B \
  -m evaluation.evaluate_instruction_switching
```

Open `results/instruction_switching/report.md` for the results, `summary.json` for denominators and validation, and `qualitative/index.html` for all 100 pairs. The same directory holds the frozen prediction ledger and masks, CSV tables, heatmaps, and `preview.png`. The compressed `report.zip` contains these report files and the complete gallery. Smoke outputs and their archive are in `results/instruction_switching/smoke/`.
