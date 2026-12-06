"""Evaluate one fixed visual cosine ranking per CLEVR reference-target pair."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_preparation.prepare_clevr import HEIGHT, WIDTH, overlay, require
from feature_extraction.extract_clip_features import (
    EMBEDDING_DIM,
    MODEL_ID,
    PILOT,
    RESULTS,
    REVISION,
    load_scene,
    read_pilot,
    required_objects,
    select_pairs,
    validate_embeddings,
)


CONDITIONS = ("color", "shape", "material")


def load_cache(path, pairs):
    with np.load(path, allow_pickle=False) as archive:
        embeddings = archive["embeddings"]
        scene_ids = archive["scene_ids"]
        object_ids = archive["object_ids"]
        metadata = json.loads(archive["metadata"].item())
    require(scene_ids.ndim == object_ids.ndim == 1 and scene_ids.size == object_ids.size,
            "Cache scene IDs and object IDs do not align")
    keys = list(zip(scene_ids.tolist(), object_ids.tolist()))
    validate_embeddings(embeddings, keys)
    require(set(keys) == required_objects(pairs) and metadata["pair_ids"] == list(pairs),
            "Cached objects do not match the selected pairs")
    require(metadata["model_id"] == MODEL_ID and metadata["revision"] == REVISION
            and metadata["embedding_dim"] == EMBEDDING_DIM,
            "Cache checkpoint or projection dimension does not match the baseline")
    return dict(zip(keys, embeddings)), metadata


def rank_candidates(candidate_ids, scores):
    return sorted(zip(candidate_ids, scores), key=lambda row: (-row[1], row[0]))


def score_pair(features, pair):
    candidates = np.stack([features[pair.target_scene_id, obj] for obj in pair.candidate_ids])
    scores = candidates @ features[pair.reference]
    require(np.isfinite(scores).all() and np.max(np.abs(scores)) <= 1 + 1e-6,
            f"Cosine scores out of range for {pair.reference}")
    return rank_candidates(pair.candidate_ids, scores.tolist())


def average_precision(ranking, positives):
    ap = 0.0
    seen = hits = 0
    for _, tied_rows in groupby(ranking, key=itemgetter(1)):
        group = list(tied_rows)
        group_hits = sum(obj in positives for obj, _ in group)
        seen += len(group)
        hits += group_hits
        ap += (group_hits / len(positives)) * (hits / seen)
    return ap


def check_metric_examples():
    ranking = rank_candidates((1, 2, 3, 4), (0.9, 0.8, 0.8, 0.7))
    require(np.isclose(average_precision(ranking, {2, 4}), 5 / 12),
            "AP check failed at a tied score threshold")
    tied_top = rank_candidates((9, 2), (0.5, 0.5))
    require(tied_top[0][0] == 2 and average_precision(tied_top, {9}) == 0.5,
            "AP or top-1 tie-break check failed")


def evaluate_episodes(episodes, rankings):
    metrics, scores = [], []
    ground_truth = defaultdict(dict)
    for episode in episodes:
        pair_id, condition = episode["pair_id"], episode["condition"]
        ranking = rankings[pair_id]
        candidates = set(episode["candidate_object_ids"])
        positives = set(episode["positive_object_ids"])
        require(candidates == {obj for obj, _ in ranking} and len(candidates) == len(ranking),
                f"Ranked candidates differ from {episode['episode_id']}")
        require(positives and positives < candidates and len(positives) == len(episode["positive_object_ids"]),
                f"Invalid labels for {episode['episode_id']}")
        require(condition in CONDITIONS and condition not in ground_truth[pair_id],
                f"Unexpected or duplicate condition for {pair_id}")
        ground_truth[pair_id][condition] = positives

        identity = {key: episode[key] for key in ("episode_id", "pair_id", "condition")}
        ap = average_precision(ranking, positives)
        require(0 <= ap <= 1, f"AP out of range for {episode['episode_id']}")
        metrics.append({
            **identity,
            "ap": ap,
            "top1_hit": int(ranking[0][0] in positives),
            "candidate_count": len(ranking),
            "positive_count": len(positives),
        })
        for rank, (obj, similarity) in enumerate(ranking, start=1):
            scores.append({
                **identity,
                "reference_scene_id": episode["reference_scene_id"],
                "reference_object_id": episode["reference_object_id"],
                "target_scene_id": episode["target_scene_id"],
                "target_object_id": obj,
                "cosine_similarity": similarity,
                "rank": rank,
                "is_positive": int(obj in positives),
            })
    require(ground_truth.keys() == rankings.keys()
            and all(positives.keys() == set(CONDITIONS) for positives in ground_truth.values()),
            "Every pair must have all three conditions")
    return metrics, scores, ground_truth


def aggregate(metrics):
    total = sum(row["candidate_count"] for row in metrics)
    positives = sum(row["positive_count"] for row in metrics)
    return {
        "episodes": len(metrics),
        "mAP": mean(row["ap"] for row in metrics),
        "top1_hit_rate": mean(row["top1_hit"] for row in metrics),
        "candidate_count": total,
        "positive_count": positives,
        "negative_count": total - positives,
        "positive_prevalence": positives / total,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def validate_score_file(path, episodes, rankings):
    with path.open(encoding="utf-8", newline="") as file:
        groups = groupby(csv.DictReader(file), key=itemgetter("episode_id"))
        for episode, (episode_id, rows) in zip(episodes, groups, strict=True):
            require(episode_id == episode["episode_id"], "Saved scores have an unexpected episode ID")
            ranking = rankings[episode["pair_id"]]
            positives = set(episode["positive_object_ids"])
            for rank, (row, (obj, similarity)) in enumerate(zip(rows, ranking, strict=True), start=1):
                require(all(row[key] == str(episode[key]) for key in (
                    "pair_id", "condition", "reference_scene_id", "reference_object_id", "target_scene_id",
                )), f"Saved score identity differs from {episode_id}")
                require((int(row["target_object_id"]), float(row["cosine_similarity"]), int(row["rank"]))
                        == (obj, similarity, rank), f"Saved ranking differs for {episode_id}")
                require(int(row["is_positive"]) == int(obj in positives),
                        f"Saved label differs for {episode_id}, candidate {obj}")


def make_preview(path, dataset, scene_paths, pairs, rankings, ground_truth):
    selected = list(pairs.items())[:4]
    gap, header, row_height, info_width = 8, 28, HEIGHT + 31, 312
    sheet = Image.new("RGB", (2 * WIDTH + info_width + 4 * gap, header + row_height * len(selected)),
                      "#151b23")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=14)
    blue = "#b9c9dc"
    x_ref, x_target, x_info = gap, WIDTH + 2 * gap, 2 * WIDTH + 3 * gap
    for x, title in ((x_ref, "Marked reference"), (x_target, "Target candidate IDs"),
                     (x_info, "Cosine ranking and ground truth")):
        draw.text((x, 6), title, font=font, fill="white")
    for index, (pair_id, pair) in enumerate(selected):
        y = header + index * row_height
        reference_scene, reference_obj = pair.reference
        rgb, instances = load_scene(dataset, scene_paths, reference_scene)
        sheet.paste(overlay(Image.fromarray(rgb), instances == reference_obj), (x_ref, y + 22))
        target_rgb, target_instances = load_scene(dataset, scene_paths, pair.target_scene_id)
        sheet.paste(Image.fromarray(target_rgb), (x_target, y + 22))
        draw.text((x_ref, y), f"{pair_id} · {reference_scene} #{reference_obj}", font=small, fill=blue)
        draw.text((x_target, y), pair.target_scene_id, font=small, fill=blue)

        for rank, (obj, similarity) in enumerate(rankings[pair_id], start=1):
            ys, xs = np.nonzero(target_instances == obj)
            center = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
            draw.text((x_target + int(xs[center]), y + 22 + int(ys[center])), str(obj),
                      anchor="mm", font=font, fill="white", stroke_width=2, stroke_fill="black")
            column, line = divmod(rank - 1, 5)
            draw.text((x_info + 148 * column, y + 26 + 20 * line),
                      f"{rank:>2}.  #{obj:<2}  {similarity:+.3f}", font=small,
                      fill="white" if rank == 1 else blue)

        draw.text((x_info, y + 138), "Ground-truth positive IDs", font=font, fill="white")
        for line, condition in enumerate(CONDITIONS):
            positives = ", ".join(map(str, sorted(ground_truth[pair_id][condition])))
            draw.text((x_info, y + 164 + 22 * line), f"{condition.title()}  {positives}",
                      font=small, fill=blue)
    sheet.save(path)


def evaluate(dataset, output, limit):
    require(not output.resolve().is_relative_to(dataset.resolve()), "Output must be outside the input dataset")
    scene_paths, all_episodes, pair_count = read_pilot(dataset)
    pairs = select_pairs(all_episodes, pair_count, limit)
    features, metadata = load_cache(output / "features.npz", pairs)
    rankings = {pair_id: score_pair(features, pair) for pair_id, pair in pairs.items()}
    episodes = [episode for episode in all_episodes if episode["pair_id"] in pairs]
    require(len({episode["episode_id"] for episode in episodes}) == len(episodes),
            "Episode IDs must be unique")
    check_metric_examples()
    metrics, scores, ground_truth = evaluate_episodes(episodes, rankings)
    overall = aggregate(metrics)
    summary = {
        "validation": "passed",
        "pairs": len(pairs),
        "episodes": len(episodes),
        "unique_embeddings": len(features),
        "candidate_score_rows": len(scores),
        "cosine_score_range": [min(row["cosine_similarity"] for row in scores),
                               max(row["cosine_similarity"] for row in scores)],
        "metric": "Non-interpolated AP grouped by raw score ties and top-1 hit by ascending object ID",
        "by_condition": {
            condition: aggregate([row for row in metrics if row["condition"] == condition])
            for condition in CONDITIONS
        },
        "overall": overall,
        "feature_extraction": metadata,
    }
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        write_csv(staged / "candidate_scores.csv", scores)
        validate_score_file(staged / "candidate_scores.csv", episodes, rankings)
        write_csv(staged / "episode_metrics.csv", metrics)
        make_preview(staged / "preview.png", dataset, scene_paths, pairs, rankings, ground_truth)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for name in ("candidate_scores.csv", "episode_metrics.csv", "preview.png", "summary.json"):
            (staged / name).replace(output / name)
    print(f"Validated {len(episodes)} episodes and {len(scores)} candidate scores. "
          f"mAP {overall['mAP']:.4f}, top-1 {overall['top1_hit_rate']:.4f}. "
          f"Results in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--pair-limit", type=int)
    args = parser.parse_args()
    evaluate(args.dataset, args.output, args.pair_limit)


if __name__ == "__main__":
    main()
