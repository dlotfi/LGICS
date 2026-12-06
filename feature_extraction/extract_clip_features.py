"""Cache frozen CLIP image embeddings for the fixed CLEVR pilot pairs."""

import argparse
import json
import os
import platform
from collections import Counter
from dataclasses import dataclass
from itertools import batched, groupby
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

from data_preparation.prepare_clevr import DATASET, load_png, mask_geometry, read_jsonl, require


MODEL_ID = "openai/clip-vit-base-patch16"
REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
EMBEDDING_DIM = 512
GRAY = (128, 128, 128)
PILOT = DATASET / "pilot"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "clip_baseline"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"


@dataclass(frozen=True)
class Pair:
    reference: tuple[str, int]
    target_scene_id: str
    candidate_ids: tuple[int, ...]


def read_pilot(dataset):
    summary = json.loads((dataset / "summary.json").read_text(encoding="utf-8"))
    require(summary["validation"] == "passed", "Step 01 validation must have passed")
    scenes = read_jsonl(dataset / "scenes.jsonl")
    scene_paths = {row["scene_id"]: (row["image_path"], row["instance_path"]) for row in scenes}
    episodes = read_jsonl(dataset / "episodes.jsonl")
    require(len(scene_paths) == len(scenes) == summary["converted_scenes"]
            and len(episodes) == summary["episodes"],
            "Step 01 manifest counts disagree with its validation summary")
    return scene_paths, episodes, summary["pairs"]


def select_pairs(episodes, expected_count, limit):
    pairs = {}
    counts = Counter()
    for row in episodes:
        pair_id = row["pair_id"]
        pair = Pair(
            (row["reference_scene_id"], row["reference_object_id"]),
            row["target_scene_id"],
            tuple(row["candidate_object_ids"]),
        )
        require(pairs.setdefault(pair_id, pair) == pair, f"Inconsistent scoring inputs for {pair_id}")
        counts[pair_id] += 1
    require(len(pairs) == expected_count and all(count == 3 for count in counts.values()),
            "Expected three episodes for each validated pair")
    require(limit is None or 0 < limit <= len(pairs), "--pair-limit must be within the pilot size")
    return {pair_id: pairs[pair_id] for pair_id in sorted(pairs)[:limit]}


def required_objects(pairs):
    keys = {pair.reference for pair in pairs.values()}
    keys.update((pair.target_scene_id, obj) for pair in pairs.values() for obj in pair.candidate_ids)
    return keys


def load_scene(dataset, scene_paths, scene_id):
    image_path, instance_path = scene_paths[scene_id]
    return load_png(dataset / image_path, "RGB"), load_png(dataset / instance_path, "L")


def masked_crop(rgb, instances, object_id):
    mask = instances == object_id
    require(object_id > 0 and mask.any(), f"No pixels for foreground instance {object_id}")
    _, (left, top, right, bottom) = mask_geometry(mask)
    object_pixels = mask[top:bottom, left:right]
    patch = rgb[top:bottom, left:right].copy()
    patch[~object_pixels] = GRAY
    width, height = right - left, bottom - top
    side = max(width, height)
    square = Image.new("RGB", (side, side), GRAY)
    square.paste(Image.fromarray(patch), ((side - width) // 2, (side - height) // 2))
    return square


def iter_crops(dataset, scene_paths, pairs):
    targets = {pair.target_scene_id: set(pair.candidate_ids) for pair in pairs.values()}
    for scene_id, keys in groupby(sorted(required_objects(pairs)), key=itemgetter(0)):
        rgb, instances = load_scene(dataset, scene_paths, scene_id)
        if scene_id in targets:
            require(set(np.unique(instances)) - {0} == targets[scene_id],
                    f"Target candidates differ from visible instances in {scene_id}")
        for key in keys:
            yield key, masked_crop(rgb, instances, key[1])


def save_crop_preview(path, crops, pairs):
    cell, gap, columns = 130, 8, 4
    tiles = [
        (key, role)
        for pair in list(pairs.values())[:4]
        for key, role in (
            (pair.reference, "Reference"),
            ((pair.target_scene_id, pair.candidate_ids[0]), "Candidate"),
        )
    ]
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell + gap, rows * (cell + 34) + gap), "#151b23")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for index, (key, role) in enumerate(tiles):
        x = gap + index % columns * cell
        y = gap + index // columns * (cell + 34)
        crop = crops[key].resize((cell - gap, cell - gap), Image.Resampling.NEAREST)
        sheet.paste(crop, (x, y))
        draw.text((x, y + cell - 4), f"{role} #{key[1]}", font=font, fill="white")
        draw.text((x, y + cell + 12), key[0], font=font, fill="#b9c9dc")
    sheet.save(path)


def validate_embeddings(embeddings, keys):
    require(embeddings.shape == (len(keys), EMBEDDING_DIM) and embeddings.dtype == np.float32,
            "Unexpected embedding shape or dtype")
    require(len(set(keys)) == len(keys), "Cache contains duplicate object IDs")
    require(np.isfinite(embeddings).all(), "Cache contains non-finite embeddings")
    require(np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5, rtol=0),
            "Cache contains embeddings with non-unit norms")


def extract(dataset, output, batch_size, device_name, limit, preview_crops):
    import torch
    import transformers
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    require(not output.resolve().is_relative_to(dataset.resolve()), "Output must be outside the input dataset")
    require(batch_size > 0, "--batch-size must be positive")
    scene_paths, episodes, pair_count = read_pilot(dataset)
    pairs = select_pairs(episodes, pair_count, limit)
    del episodes

    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    processor = CLIPImageProcessor.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=CHECKPOINTS)
    model, loading = CLIPVisionModelWithProjection.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=CHECKPOINTS, use_safetensors=False, weights_only=True,
        output_loading_info=True, attn_implementation="eager",
    )
    require(not (loading["missing_keys"] or loading["mismatched_keys"] or loading.get("error_msgs")),
            f"Checkpoint did not fully initialize the vision model and projection: {loading}")
    model = model.to(device=device, dtype=torch.float32).eval()
    require(model.config.projection_dim == EMBEDDING_DIM, "Unexpected CLIP projection dimension")

    preview_keys = set()
    if preview_crops:
        for pair in list(pairs.values())[:4]:
            preview_keys.update((pair.reference, (pair.target_scene_id, pair.candidate_ids[0])))
    previews = {}
    keys = []
    vectors = []
    with torch.inference_mode():
        for batch in batched(iter_crops(dataset, scene_paths, pairs), batch_size):
            batch_keys, crops = zip(*batch)
            previews.update((key, crop) for key, crop in batch if key in preview_keys)
            pixels = processor(images=list(crops), return_tensors="pt")["pixel_values"].to(device)
            projected = model(pixel_values=pixels).image_embeds.float()
            normalized = torch.nn.functional.normalize(projected, dim=1)
            vectors.append(normalized.cpu().numpy())
            keys.extend(batch_keys)
    embeddings = np.concatenate(vectors)
    validate_embeddings(embeddings, keys)
    require(set(keys) == required_objects(pairs), "Cache object IDs differ from the selected pairs")

    metadata = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "representation": "L2-normalized projected image_embeds",
        "embedding_dim": EMBEDDING_DIM,
        "dtype": "float32",
        "pair_ids": list(pairs),
        "batch_size": batch_size,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "preprocessing": {
            "crop": "tight instance-mask bounds",
            "background_rgb": GRAY,
            "padding": "center to square with background RGB; odd remainder on bottom/right",
            "image_processor": processor.to_dict(),
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": pillow_version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        np.savez(
            staged / "features.npz",
            embeddings=embeddings,
            scene_ids=np.asarray([scene_id for scene_id, _ in keys]),
            object_ids=np.asarray([object_id for _, object_id in keys], dtype=np.int64),
            metadata=np.asarray(json.dumps(metadata)),
        )
        if preview_crops:
            save_crop_preview(staged / "crop_preview.png", previews, pairs)
            (staged / "crop_preview.png").replace(output / "crop_preview.png")
        (staged / "features.npz").replace(output / "features.npz")
    print(f"Cached {len(keys)} embeddings for {len(pairs)} pairs on {device} in {output / 'features.npz'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--pair-limit", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preview-crops", action="store_true")
    args = parser.parse_args()
    extract(args.dataset, args.output, args.batch_size, args.device, args.pair_limit, args.preview_crops)


if __name__ == "__main__":
    main()
