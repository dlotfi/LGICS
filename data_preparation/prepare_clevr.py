"""Convert CLEVR with masks and construct a validated correspondence pilot."""

import argparse
import json
import random
from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from tfrecord.example_pb2 import Example
from tfrecord.reader import tfrecord_iterator


HEIGHT, WIDTH, SLOTS = 240, 320, 11
SEED = 42
MIN_AREA = 100
ATTRIBUTES = ("color", "shape", "material", "size")
INSTRUCTIONS = {
    "color": "Segment objects with the same color as the marked example.",
    "shape": "Segment objects with the same shape as the marked example.",
    "material": "Segment objects with the same material as the marked example.",
}
DATASET = Path(__file__).resolve().parents[1] / "datasets" / "CLEVR"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def byte_feature(features, name, shape):
    # The official schema stores each element as an individual one-byte string.
    values = features[name].bytes_list.value
    require(len(values) == np.prod(shape), f"Invalid {name} feature length")
    return np.fromiter(map(ord, values), dtype=np.uint8, count=len(values)).reshape(shape)


def decode_record(record):
    features = Example.FromString(record).features.feature
    image = byte_feature(features, "image", (HEIGHT, WIDTH, 3))
    masks = byte_feature(features, "mask", (SLOTS, HEIGHT, WIDTH))
    attributes = {name: byte_feature(features, name, (SLOTS,)) for name in ATTRIBUTES}
    visibility = np.asarray(features["visibility"].float_list.value)

    require(np.all((masks == 0) | (masks == 255)), "Source masks must contain 0 or 255")
    require(np.all(np.count_nonzero(masks, axis=0) == 1), "Source masks must partition the image")
    require(visibility.shape == (SLOTS,), "Invalid visibility feature length")
    require(np.all((visibility == 0) | (visibility == 1)), "Visibility must be binary")
    nonempty = np.any(masks, axis=(1, 2))
    require(nonempty[0] and visibility[0] == 1, "Missing visible background in slot 0")
    require(np.all(visibility[nonempty] == 1), "Found mask pixels in an invisible slot")
    return image, masks, attributes


def mask_geometry(mask):
    y, x = np.nonzero(mask)
    return int(x.size), [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def save_png(array, path):
    Image.fromarray(array).save(path, compress_level=3)


def convert_scenes(source, output, limit):
    scenes = []
    with closing(tfrecord_iterator(str(source), compression_type="gzip")) as records:
        for index, record in enumerate(islice(records, limit)):
            try:
                image, masks, attributes = decode_record(record)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Record {index}: {error}") from error
            scene_id = f"scene_{index:06d}"
            image_path = f"images/{scene_id}.png"
            instance_path = f"instances/{scene_id}.png"
            save_png(image, output / image_path)
            save_png(masks.argmax(axis=0).astype(np.uint8), output / instance_path)
            objects = []
            for slot in range(1, SLOTS):
                if masks[slot].any():
                    area, bbox = mask_geometry(masks[slot])
                    objects.append({
                        "object_id": slot,
                        "area": area,
                        "bbox": bbox,
                        **{name: int(codes[slot]) for name, codes in attributes.items()},
                    })
            scenes.append({
                "scene_id": scene_id,
                "record_index": index,
                "image_path": image_path,
                "instance_path": instance_path,
                "objects": objects,
            })
            if len(scenes) % 250 == 0:
                print(f"Converted {len(scenes)} scenes", flush=True)
    return scenes


def eligible_pair(reference, candidates):
    exclusive_conditions = set()
    for candidate in candidates:
        if candidate["area"] >= MIN_AREA:
            matches = [name for name in INSTRUCTIONS if candidate[name] == reference[name]]
            if len(matches) == 1:
                exclusive_conditions.add(matches[0])
    # Each exclusive positive also provides a negative for both other conditions.
    return exclusive_conditions == INSTRUCTIONS.keys()


def sample_pairs(scenes, count):
    rng = random.Random(SEED)
    shuffled = sorted(scenes, key=lambda scene: scene["record_index"])
    rng.shuffle(shuffled)
    middle = len(shuffled) // 2
    references, targets = shuffled[:middle], shuffled[middle:]
    pairs = []
    for reference in references:
        objects = [obj for obj in reference["objects"] if obj["area"] >= MIN_AREA]
        rng.shuffle(objects)
        match = next(
            ((index, obj) for index, target in enumerate(targets)
             for obj in objects if eligible_pair(obj, target["objects"])),
            None,
        )
        if match is not None:
            index, obj = match
            pairs.append((reference, obj, targets.pop(index)))
            if len(pairs) == count:
                break
    return pairs


def build_episodes(pairs):
    episodes = []
    for index, (reference, obj, target) in enumerate(pairs):
        pair_id = f"pair_{index:03d}"
        candidates = target["objects"]
        for condition, instruction in INSTRUCTIONS.items():
            episode_id = f"{pair_id}_{condition}"
            episodes.append({
                "episode_id": episode_id,
                "pair_id": pair_id,
                "reference_scene_id": reference["scene_id"],
                "reference_object_id": obj["object_id"],
                "target_scene_id": target["scene_id"],
                "condition": condition,
                "instruction": instruction,
                "candidate_object_ids": [candidate["object_id"] for candidate in candidates],
                "positive_object_ids": [
                    candidate["object_id"] for candidate in candidates
                    if candidate[condition] == obj[condition]
                ],
                "ground_truth_mask_path": f"ground_truth/{episode_id}.png",
            })
    return episodes


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load_png(path, mode):
    with Image.open(path) as image:
        require(image.format == "PNG" and image.mode == mode and image.size == (WIDTH, HEIGHT),
                f"Invalid PNG format, mode or dimensions for {path}")
        return np.array(image)


def save_ground_truth(output, scenes, episodes):
    for episode in episodes:
        target = scenes[episode["target_scene_id"]]
        instances = load_png(output / target["instance_path"], "L")
        union = np.isin(instances, episode["positive_object_ids"])
        save_png(union.astype(np.uint8) * 255, output / episode["ground_truth_mask_path"])


def validate_scenes(output, scenes, source):
    for index, scene in enumerate(scenes):
        require(scene["record_index"] == index, "Scene record indices must be consecutive")
        image = load_png(output / scene["image_path"], "RGB")
        instances = load_png(output / scene["instance_path"], "L")
        ids = [obj["object_id"] for obj in scene["objects"]]
        require(ids == sorted(set(np.unique(instances)) - {0}) and 0 in instances,
                f"Instance IDs disagree with metadata for {scene['scene_id']}")
        for obj in scene["objects"]:
            area, bbox = mask_geometry(instances == obj["object_id"])
            require(area == obj["area"] and bbox == obj["bbox"],
                    f"Geometry disagrees with metadata for {scene['scene_id']}")
        if index == 0:
            with closing(tfrecord_iterator(str(source), compression_type="gzip")) as records:
                source_image, source_masks, attributes = decode_record(next(records))
            require(np.array_equal(source_image, image), "First RGB PNG differs from source")
            for slot in range(SLOTS):
                require(np.array_equal(source_masks[slot] != 0, instances == slot),
                        f"First instance PNG differs from source mask in slot {slot}")
            for obj in scene["objects"]:
                require(all(obj[name] == attributes[name][obj["object_id"]] for name in ATTRIBUTES),
                        "First scene attributes differ from source")


def validate_episodes(output, scenes, episodes, count):
    expected = build_episodes(sample_pairs(scenes.values(), count))
    require(len(episodes) == count * len(INSTRUCTIONS) and episodes == expected,
            "The saved episode manifest differs from deterministic selection")
    used_scenes = set()
    counts = {name: {"episodes": 0, "positive_candidates": 0, "negative_candidates": 0}
              for name in INSTRUCTIONS}
    for start in range(0, len(episodes), len(INSTRUCTIONS)):
        group = episodes[start:start + len(INSTRUCTIONS)]
        reference_id = group[0]["reference_scene_id"]
        target_id = group[0]["target_scene_id"]
        require(reference_id != target_id and not used_scenes.intersection((reference_id, target_id)),
                "A reference or target scene is reused")
        used_scenes.update((reference_id, target_id))
        reference = next(obj for obj in scenes[reference_id]["objects"]
                         if obj["object_id"] == group[0]["reference_object_id"])
        require(reference["area"] >= MIN_AREA, "Reference object is below the area threshold")
        target = scenes[target_id]
        candidates = {obj["object_id"]: obj for obj in target["objects"]}
        instances = load_png(output / target["instance_path"], "L")
        positives = {
            name: {object_id for object_id, candidate in candidates.items()
                   if candidate[name] == reference[name]}
            for name in INSTRUCTIONS
        }
        for episode in group:
            name = episode["condition"]
            matching_ids = positives[name]
            competing_ids = set.union(*(ids for other, ids in positives.items() if other != name))
            negative_count = len(candidates) - len(matching_ids)
            require(matching_ids and negative_count > 0, f"Missing positive or negative for {name}")
            require(any(candidates[object_id]["area"] >= MIN_AREA
                        for object_id in matching_ids - competing_ids),
                    f"Missing eligible exclusive match for {name}")
            require(episode["candidate_object_ids"] == list(candidates)
                    and episode["positive_object_ids"] == sorted(matching_ids),
                    f"Episode object IDs disagree with scene metadata for {name}")
            union = np.zeros((HEIGHT, WIDTH), dtype=bool)
            for object_id in matching_ids:
                union |= instances == object_id
            mask = load_png(output / episode["ground_truth_mask_path"], "L")
            require(np.array_equal(mask, union.astype(np.uint8) * 255),
                    f"Incorrect ground truth for {episode['episode_id']}")
            counts[name]["episodes"] += 1
            counts[name]["positive_candidates"] += len(matching_ids)
            counts[name]["negative_candidates"] += negative_count
    return counts


def overlay(image, mask):
    """Draw a white contour just outside the mask, preserving its RGB pixels."""
    mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
    outline = ImageChops.subtract(mask_image.filter(ImageFilter.MaxFilter(3)), mask_image)
    result = image.copy()
    result.paste((255, 255, 255), mask=outline)
    return result


def make_preview(output, episodes, scenes):
    columns = ("Marked reference", "Same color", "Same shape", "Same material")
    first_episodes = episodes[:4 * len(INSTRUCTIONS)]
    rows = len(first_episodes) // len(INSTRUCTIONS)
    gap = 8
    header = 28
    preview = Image.new("RGB", (4 * WIDTH + 5 * gap, header + rows * (HEIGHT + gap)), "#161a22")
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=17)
    for column, title in enumerate(columns):
        draw.text((gap + column * (WIDTH + gap), 5), title, font=font, fill="white")
    for row in range(rows):
        group = first_episodes[row * len(INSTRUCTIONS):(row + 1) * len(INSTRUCTIONS)]
        reference = scenes[group[0]["reference_scene_id"]]
        target = scenes[group[0]["target_scene_id"]]
        reference_rgb = Image.fromarray(load_png(output / reference["image_path"], "RGB"))
        target_rgb = Image.fromarray(load_png(output / target["image_path"], "RGB"))
        reference_mask = load_png(output / reference["instance_path"], "L") == group[0]["reference_object_id"]
        y = header + row * (HEIGHT + gap)
        preview.paste(overlay(reference_rgb, reference_mask), (gap, y))
        for column, episode in enumerate(group, start=1):
            mask = load_png(output / episode["ground_truth_mask_path"], "L") != 0
            preview.paste(overlay(target_rgb, mask), (gap + column * (WIDTH + gap), y))
    preview.save(output / "preview.png")


def prepare(source, output, limit, count):
    require(not output.exists() and not output.is_symlink(), f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        for directory in ("images", "instances", "ground_truth"):
            (staging / directory).mkdir(parents=True)
        scenes = convert_scenes(source, staging, limit)
        pairs = sample_pairs(scenes, count)
        if len(pairs) < count:
            detail = (f"Try --limit {limit * 2}." if len(scenes) == limit else "Source archive exhausted.")
            raise ValueError(f"Found {len(pairs)} of {count} requested pairs in {len(scenes)} scenes. {detail}")
        episodes = build_episodes(pairs)
        write_jsonl(staging / "scenes.jsonl", scenes)
        write_jsonl(staging / "episodes.jsonl", episodes)
        save_ground_truth(staging, {scene["scene_id"]: scene for scene in scenes}, episodes)

        scenes = read_jsonl(staging / "scenes.jsonl")
        episodes = read_jsonl(staging / "episodes.jsonl")
        validate_scenes(staging, scenes, source)
        by_id = {scene["scene_id"]: scene for scene in scenes}
        require(len(by_id) == len(scenes), "Scene IDs must be unique")
        condition_counts = validate_episodes(staging, by_id, episodes, count)
        make_preview(staging, episodes, by_id)
        objects = [obj for scene in scenes for obj in scene["objects"]]
        summary = {
            "converted_scenes": len(scenes),
            "visible_objects": len(objects),
            "pairs": len(pairs),
            "episodes": len(episodes),
            "by_condition": condition_counts,
            "attribute_code_counts": {
                name: dict(sorted(Counter(obj[name] for obj in objects).items())) for name in ATTRIBUTES
            },
            "seed": SEED,
            "conversion_limit": limit,
            "minimum_reference_area_pixels": MIN_AREA,
            "minimum_exclusive_positive_area_pixels": MIN_AREA,
            "validation": "passed",
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Validated {len(scenes)} scenes, {len(objects)} objects, {len(pairs)} pairs, "
          f"and {len(episodes)} episodes in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATASET / "clevr_with_masks_train.tfrecords")
    parser.add_argument("--output", type=Path, default=DATASET / "pilot")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--pairs", type=int, default=100)
    args = parser.parse_args()
    if args.limit < 1 or args.pairs < 1:
        parser.error("--limit and --pairs must be positive")
    try:
        prepare(args.input, args.output, args.limit, args.pairs)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
