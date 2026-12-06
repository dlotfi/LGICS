"""Build inference inputs without target annotations."""

import argparse
from pathlib import Path

import numpy as np

from data_preparation.prepare_clevr import INSTRUCTIONS, load_png, read_jsonl, require, save_png, write_jsonl
from feature_extraction.extract_clip_features import PILOT, PROJECT_ROOT


ROOT = PROJECT_ROOT / "results" / "conditional_segmentation"
DEV = PILOT.parent / "segmentation_dev"


def build_inputs(output):
    output.mkdir(parents=True, exist_ok=True)
    references = output / "reference_masks"
    references.mkdir(exist_ok=True)
    scenes = {row["scene_id"]: row for row in read_jsonl(PILOT / "scenes.jsonl")}
    episodes = read_jsonl(PILOT / "episodes.jsonl")
    pairs = {}
    for row in episodes:
        pair_id = row["pair_id"]
        allowed = {
            "pair_id": pair_id, "reference_scene_id": row["reference_scene_id"],
            "reference_object_id": row["reference_object_id"], "target_scene_id": row["target_scene_id"],
        }
        if pair_id not in pairs:
            ref = scenes[row["reference_scene_id"]]
            target = scenes[row["target_scene_id"]]
            mask = load_png(PILOT / ref["instance_path"], "L") == row["reference_object_id"]
            require(mask.any(), f"Empty reference mask for {pair_id}")
            mask_path = references / f"{pair_id}.png"
            save_png(mask.astype(np.uint8) * 255, mask_path)
            pairs[pair_id] = {
                **allowed, "reference_image": str((PILOT / ref["image_path"]).resolve()),
                "reference_mask": str(mask_path.resolve()),
                "target_image": str((PILOT / target["image_path"]).resolve()), "episodes": {},
            }
        require(all(pairs[pair_id][key] == value for key, value in allowed.items()), "Inconsistent pilot pair")
        require(row["instruction"] == INSTRUCTIONS[row["condition"]], "Unexpected instruction")
        pairs[pair_id]["episodes"][row["condition"]] = row["episode_id"]
    require(len(pairs) == 100 and all(set(pair["episodes"]) == set(INSTRUCTIONS) for pair in pairs.values()),
            "Invalid pilot pairs")
    eval_path = output / "evaluation_inference.jsonl"
    write_jsonl(eval_path, list(pairs.values()))
    dev = read_jsonl(DEV / "inference.jsonl")
    for pair in dev:
        for key in ("reference_image", "reference_mask", "target_image"):
            pair[key] = str((DEV / pair[key]).resolve())
    write_jsonl(output / "development_inference.jsonl", dev)
    print(f"Prepared sanitized inference manifests for {len(dev)} development and {len(pairs)} evaluation pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    build_inputs(parser.parse_args().output)
