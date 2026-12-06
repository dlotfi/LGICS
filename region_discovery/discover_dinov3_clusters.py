"""Discover a full target partition using pinned INSID3 clustering and DINOv3."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from data_preparation.prepare_clevr import HEIGHT, WIDTH, mask_geometry, read_jsonl, require
from data_preparation.segmentation_inputs import ROOT
from feature_extraction.extract_clip_features import CHECKPOINTS, PROJECT_ROOT


INSID3_COMMIT = "0c165a10cf52ab91f335883d06260de86854adbe"
DINO_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
CHECKPOINT = CHECKPOINTS / "dinov3_vit16" / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
WEIGHT_HASH = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
SIZE, PATCH, TAU = 1024, 16, 0.6


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def split_inputs(root, split):
    source = "evaluation" if split == "evaluation" else "development"
    path = root / f"{source}_inference.jsonl"
    pairs = sorted(read_jsonl(path), key=lambda row: row["pair_id"])
    return (pairs[:4] if split == "smoke" else pairs), path


def verify_source(path, commit):
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()
    require(revision == commit and not status, f"Expected a clean checkout of {commit} at {path}")


def transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def discover(root, split, checkpoint, dino, insid3, device_name):
    import sklearn
    import torch
    import torchvision

    start = time.monotonic()
    pairs, manifest = split_inputs(root, split)
    targets = {row["target_scene_id"]: row["target_image"] for row in pairs}
    require(len(targets) == len(pairs), "Unexpected repeated target scenes")
    verify_source(dino, DINO_COMMIT)
    verify_source(insid3, INSID3_COMMIT)
    require(checkpoint.is_file() and digest(checkpoint) == WEIGHT_HASH, "Missing or incompatible official DINOv3 weights")
    module_spec = importlib.util.spec_from_file_location("insid3_clustering", insid3 / "utils/clustering.py")
    clustering = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(clustering)
    sys.path.insert(0, str(dino.resolve()))
    try:
        from dinov3.hub.backbones import dinov3_vitl16
        model = dinov3_vitl16(pretrained=False)
    finally:
        sys.path.pop(0)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    device = torch.device(device_name)
    model = model.to(device).eval().requires_grad_(False)
    preprocess = transform()
    output = root / split
    (output / "clusters").mkdir(parents=True, exist_ok=True)
    index = {}
    with torch.inference_mode():
        for scene, target_path in sorted(targets.items()):
            with Image.open(target_path) as image:
                require(image.size == (WIDTH, HEIGHT), f"Invalid target size for {scene}")
                pixels = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                features = model.get_intermediate_layers(pixels, n=1, reshape=True)[0]
            require(tuple(features.shape) == (1, 1024, SIZE // PATCH, SIZE // PATCH),
                    f"Invalid patch layout for {scene}: {features.shape}")
            require(torch.isfinite(features).all() and (features.norm(dim=1) > 0).all(),
                    f"Invalid patches for {scene}")
            features = torch.nn.functional.normalize(features, p=2, dim=1)
            flat = features[0].flatten(1).T
            labels = clustering.agglomerative_clustering(flat, TAU).reshape(SIZE // PATCH, SIZE // PATCH)
            grid = labels.cpu().numpy().astype(np.int32)
            resized = np.asarray(Image.fromarray(grid).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST))
            surviving, dense = np.unique(resized, return_inverse=True)
            # IDs are one-based; every pixel belongs to a discovered region.
            dense = (dense.reshape(HEIGHT, WIDTH) + 1).astype(np.uint16)
            relative = f"clusters/{scene}.npy"
            np.save(output / relative, dense, allow_pickle=False)
            regions = []
            for cluster_id, patch_id in enumerate(surviving, 1):
                area, bbox = mask_geometry(dense == cluster_id)
                regions.append({"id": cluster_id, "patch_label": int(patch_id), "area": area, "bbox": bbox})
            require(sum(region["area"] for region in regions) == WIDTH * HEIGHT, "Incomplete partition")
            index[scene] = {"map": relative, "map_sha256": digest(output / relative), "regions": regions,
                            "lost_patch_labels": sorted(set(np.unique(grid).tolist()) - set(surviving.tolist()))}
            print(f"{split} {scene} {len(regions)} clusters", flush=True)
    details = {
        "manifest_sha256": digest(manifest), "dinov3_commit": DINO_COMMIT, "insid3_commit": INSID3_COMMIT,
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": WEIGHT_HASH, "backbone": "dinov3_vitl16",
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "input_size": [SIZE, SIZE], "patch_size": PATCH, "normalization": "ImageNet",
        "resize": "direct bilinear RGB resize, nearest inverse label resize", "tau": TAU,
        "patch_layer": "last normalized patch tokens in row-major order",
        "autocast": "bfloat16" if device.type == "cuda" else None,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__, "sklearn": sklearn.__version__},
        "runtime_seconds": time.monotonic() - start, "targets": index,
    }
    (output / "cluster_index.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("smoke", "dev", "evaluation"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dino", type=Path, default=PROJECT_ROOT / "external" / "dinov3")
    parser.add_argument("--insid3", type=Path, default=PROJECT_ROOT / "external" / "insid3")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    discover(args.root, args.split, args.checkpoint, args.dino, args.insid3, args.device)
