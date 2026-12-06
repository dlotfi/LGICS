"""Prepare label-separated development episodes and sanitized inference inputs."""

import argparse
import random
from pathlib import Path

import numpy as np

from data_preparation.prepare_clevr import INSTRUCTIONS, build_episodes, eligible_pair, load_png, read_jsonl, require, save_png, write_jsonl
from feature_extraction.extract_clip_features import PILOT


DEV = PILOT.parent / "segmentation_dev"


def prepare(output):
    require(not output.exists(), f"Output already exists: {output}")
    scenes = read_jsonl(PILOT / "scenes.jsonl")
    pilot = read_jsonl(PILOT / "episodes.jsonl")
    used = {row["reference_scene_id"] for row in pilot} | {row["target_scene_id"] for row in pilot}
    available = sorted((scene for scene in scenes if scene["scene_id"] not in used),
                       key=lambda scene: scene["record_index"])
    rng = random.Random(43)
    rng.shuffle(available)
    references, targets = available[:len(available) // 2], available[len(available) // 2:]
    pairs = []
    for reference in references:
        objects = [obj for obj in reference["objects"] if obj["area"] >= 100]
        rng.shuffle(objects)
        match = next(((index, obj) for index, target in enumerate(targets)
                      for obj in objects if eligible_pair(obj, target["objects"])), None)
        if match is not None:
            index, obj = match
            pairs.append((reference, obj, targets.pop(index)))
            if len(pairs) == 20:
                break
    require(len(pairs) == 20, f"Only {len(pairs)} valid development pairs found")
    selected_ids = [scene["scene_id"] for reference, _, target in pairs for scene in (reference, target)]
    require(len(set(selected_ids)) == 40 and not used.intersection(selected_ids), "Development scene leakage")
    output.mkdir(parents=True)
    (output / "ground_truth").mkdir()
    (output / "references").mkdir()
    by_id = {scene["scene_id"]: scene for scene in scenes}
    episodes = build_episodes(pairs)
    inference = []
    for index, (reference, obj, target) in enumerate(pairs):
        pair_id = f"dev_{index:03d}"
        ref = load_png(PILOT / reference["instance_path"], "L") == obj["object_id"]
        ref_path = f"references/{pair_id}.png"
        save_png(ref.astype(np.uint8) * 255, output / ref_path)
        inference.append({
            "pair_id": pair_id, "reference_scene_id": reference["scene_id"], "reference_object_id": obj["object_id"],
            "reference_image": str(Path("../pilot") / reference["image_path"]),
            "reference_mask": ref_path, "target_scene_id": target["scene_id"],
            "target_image": str(Path("../pilot") / target["image_path"]),
            "episodes": {condition: f"{pair_id}_{condition}" for condition in INSTRUCTIONS},
        })
    for row in episodes:
        row["pair_id"] = row["pair_id"].replace("pair_", "dev_", 1)
        row["episode_id"] = f'{row["pair_id"]}_{row["condition"]}'
        row["ground_truth_mask_path"] = f'ground_truth/{row["episode_id"]}.png'
        scene = by_id[row["target_scene_id"]]
        instances = load_png(PILOT / scene["instance_path"], "L")
        save_png(np.isin(instances, row["positive_object_ids"]).astype(np.uint8) * 255,
                 output / row["ground_truth_mask_path"])
    write_jsonl(output / "episodes.jsonl", episodes)
    write_jsonl(output / "inference.jsonl", inference)
    print(f"Prepared {len(pairs)} disjoint development pairs and {len(episodes)} episodes in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEV)
    prepare(parser.parse_args().output)
