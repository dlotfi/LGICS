# Language Guided In-Context Segmentation

This pilot measures whether language can change which visual attributes determine object correspondence. Step 01 builds a fixed CLEVR pilot with oracle instance masks. Step 02 measures a frozen CLIP visual-only baseline on those same pairs.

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
