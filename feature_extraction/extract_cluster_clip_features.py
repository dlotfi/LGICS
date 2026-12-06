"""Encode reference masks and every discovered region with the pinned CLIP model."""

import argparse
import json
import time
from itertools import batched
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_preparation.prepare_clevr import HEIGHT, WIDTH, load_png, mask_geometry, require
from data_preparation.segmentation_inputs import ROOT
from feature_extraction.extract_clip_features import (
    CHECKPOINTS, EMBEDDING_DIM, MODEL_ID, RESULTS, REVISION, masked_crop, validate_embeddings,
)
from region_discovery.discover_dinov3_clusters import digest, split_inputs


def load_partition(output, index, scene):
    entry = index[scene]
    path = output / entry["map"]
    require(digest(path) == entry["map_sha256"], f"Cluster map changed for {scene}")
    labels = np.load(path, allow_pickle=False)
    ids = [region["id"] for region in entry["regions"]]
    require(labels.shape == (HEIGHT, WIDTH) and labels.dtype == np.uint16
            and ids == list(range(1, len(ids) + 1)) and np.unique(labels).tolist() == ids,
            f"Invalid partition for {scene}")
    return labels


def crops(pairs, output, index):
    for pair in pairs:
        scene, obj = pair["reference_scene_id"], pair["reference_object_id"]
        rgb = load_png(Path(pair["reference_image"]), "RGB")
        mask = load_png(Path(pair["reference_mask"]), "L")
        require(mask.any() and np.isin(mask, [0, 255]).all(), f"Invalid reference mask for {scene}")
        yield ("reference", scene, obj), masked_crop(rgb, mask > 0, 1)
        scene = pair["target_scene_id"]
        rgb = load_png(Path(pair["target_image"]), "RGB")
        labels = load_partition(output, index, scene)
        for region in index[scene]["regions"]:
            cluster_id = region["id"]
            require(mask_geometry(labels == cluster_id) == (region["area"], region["bbox"]),
                    f"Region geometry changed for {scene}, cluster {cluster_id}")
            yield ("cluster", scene, cluster_id), masked_crop(rgb, labels, cluster_id)


def crop_preview(path, samples):
    image = Image.new("RGB", (432, 142 * len(samples)), "#151b23")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    for row, (pair_id, tiles) in enumerate(samples.items()):
        for col, (label, crop) in enumerate(tiles):
            x, y = 8 + 144 * col, 142 * row
            image.paste(crop.resize((112, 112), Image.Resampling.NEAREST), (x, y + 3))
            draw.text((x, y + 119), f"{pair_id} {label}", font=font, fill="white")
    image.save(path)


def extract(root, split, device_name, batch_size, checkpoint_cache):
    import torch
    import transformers
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    start = time.monotonic()
    require(batch_size > 0, "Batch size must be positive")
    pairs, manifest = split_inputs(root, split)
    output = root / split
    index_path = output / "cluster_index.json"
    discovery = json.loads(index_path.read_text())
    index = discovery["targets"]
    require(discovery["manifest_sha256"] == digest(manifest)
            and set(index) == {pair["target_scene_id"] for pair in pairs}, "Incompatible cluster index")
    earlier = json.loads((RESULTS / "summary.json").read_text())["feature_extraction"]
    require((earlier["model_id"], earlier["revision"], earlier["embedding_dim"])
            == (MODEL_ID, REVISION, EMBEDDING_DIM), "Incompatible Step 02 CLIP metadata")
    device = torch.device(device_name)
    processor = CLIPImageProcessor.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=checkpoint_cache, local_files_only=True,
    )
    require(processor.to_dict() == earlier["preprocessing"]["image_processor"], "CLIP processor changed")
    model, loading = CLIPVisionModelWithProjection.from_pretrained(
        MODEL_ID, revision=REVISION, cache_dir=checkpoint_cache, local_files_only=True,
        use_safetensors=False, weights_only=True, output_loading_info=True, attn_implementation="eager",
    )
    require(not (loading["missing_keys"] or loading["mismatched_keys"] or loading.get("error_msgs")),
            "CLIP image projection failed to load")
    model = model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    keys, vectors, preview = [], [], {}
    preview_keys = {}
    for pair in pairs[:4]:
        target = pair["target_scene_id"]
        regions = sorted(index[target]["regions"], key=lambda region: (region["area"], region["id"]))
        preview[pair["pair_id"]] = []
        preview_keys["reference", pair["reference_scene_id"], pair["reference_object_id"]] = (pair["pair_id"], "ref")
        for region in (regions[-1], regions[0]):
            preview_keys["cluster", target, region["id"]] = (pair["pair_id"], f'#{region["id"]}')
    with torch.inference_mode():
        for batch in batched(crops(pairs, output, index), batch_size):
            for key, crop in batch:
                if key in preview_keys:
                    pair_id, label = preview_keys[key]
                    preview[pair_id].append((label, crop))
            pixels = processor(images=[crop for _, crop in batch], return_tensors="pt")["pixel_values"].to(device)
            vectors.append(torch.nn.functional.normalize(model(pixel_values=pixels).image_embeds.float(), dim=1).cpu().numpy())
            keys.extend(key for key, _ in batch)
    embeddings = np.concatenate(vectors)
    validate_embeddings(embeddings, keys)
    require(len(keys) == len(pairs) + sum(len(row["regions"]) for row in index.values()), "Missing embeddings")
    metadata = {
        "model_id": MODEL_ID, "revision": REVISION, "preprocessing": earlier["preprocessing"],
        "manifest_sha256": digest(manifest), "cluster_index_sha256": digest(index_path),
        "device": str(device), "batch_size": batch_size, "runtime_seconds": time.monotonic() - start,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__},
    }
    np.savez(output / "features.npz", embeddings=embeddings,
             roles=np.array([role for role, _, _ in keys]), scene_ids=np.array([scene for _, scene, _ in keys]),
             region_ids=np.array([region for _, _, region in keys]), metadata=json.dumps(metadata))
    if split == "smoke":
        crop_preview(output / "crop_preview.png", preview)
    print(f"{split}: encoded {len(keys)} references and clusters in {metadata['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("smoke", "dev", "evaluation"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint-cache", type=Path, default=CHECKPOINTS)
    args = parser.parse_args()
    extract(args.root, args.split, args.device, args.batch_size, args.checkpoint_cache)
