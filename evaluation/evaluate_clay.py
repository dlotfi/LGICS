"""Evaluate a CLAY prompt-bank adaptation on the frozen CLEVR pilot."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_preparation.prepare_clevr import HEIGHT, INSTRUCTIONS, WIDTH, overlay, require
from evaluation.evaluate_cosine_baseline import (
    CONDITIONS, aggregate, average_precision, check_metric_examples, load_cache, rank_candidates,
    score_pair, write_csv,
)
from feature_extraction.extract_clip_features import (
    CHECKPOINTS, EMBEDDING_DIM, PILOT, PROJECT_ROOT, RESULTS as BASELINE,
    load_scene, read_pilot, select_pairs,
)
from similarity.clay import RANK, Subspace, build_subspace, normalize, project, validate_subspace


RESULTS = PROJECT_ROOT / "results" / "clay"
PROMPTS = PROJECT_ROOT / "text_conditioning" / "clay_prompts.json"
UPSTREAM = "a3f1890c115ba2caf0221456ae781bcf06a817ab"
METHOD = "CLAY prompt-bank adaptation with training-free, transductive gallery-level alignment"


def encode_prompts(banks, model_id, revision):
    import torch
    import transformers
    from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

    tokenizer = CLIPTokenizerFast.from_pretrained(
        model_id, revision=revision, cache_dir=CHECKPOINTS, local_files_only=True,
    )
    model, loading = CLIPTextModelWithProjection.from_pretrained(
        model_id, revision=revision, cache_dir=CHECKPOINTS, local_files_only=True,
        use_safetensors=False, weights_only=True, output_loading_info=True,
    )
    require(not (loading["missing_keys"] or loading["mismatched_keys"] or loading.get("error_msgs")),
            f"Checkpoint did not fully initialize the text encoder and projection: {loading}")
    model.eval().requires_grad_(False)
    require(model.config.projection_dim == EMBEDDING_DIM, "Unexpected text projection dimension")
    features = {}
    with torch.inference_mode():
        for condition, prompts in banks.items():
            tokens = tokenizer(prompts, padding="max_length",
                               max_length=model.config.max_position_embeddings, return_tensors="pt")
            length = tokens["input_ids"].shape[1]
            require(length <= model.config.max_position_embeddings, f"{condition} prompt is too long")
            vectors = model(**tokens).text_embeds.cpu().numpy().astype(np.float64)
            require(vectors.shape == (len(prompts), EMBEDDING_DIM), f"Invalid {condition} text features")
            features[condition] = normalize(vectors, f"{condition} text features")
    return features, {"torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu"}


def subspaces_for_run(image_metadata, gallery_mean, sample):
    prompt_bytes = PROMPTS.read_bytes()
    banks = json.loads(prompt_bytes)
    require(set(banks) == set(CONDITIONS) and all(len(bank) == len(set(bank)) == 100
                                                for bank in banks.values()),
            "Expected three frozen banks of 100 distinct prompts")
    with (BASELINE / "features.npz").open("rb") as file:
        image_hash = hashlib.file_digest(file, "sha256").hexdigest()
    configuration = {
        "method": METHOD,
        "upstream_commit": UPSTREAM,
        "model_id": image_metadata["model_id"],
        "revision": image_metadata["revision"],
        "embedding_dim": EMBEDDING_DIM,
        "requested_rank": RANK,
        "center_tangents_before_svd": True,
        "gallery_size": 723,
        "gallery_mean_convention": "Normalized mean of all unique target features, excluding references",
        "prompt_source": "Fixed, manually authored photographic descriptions for generic attribute values",
        "prompt_counts": {condition: len(bank) for condition, bank in banks.items()},
        "prompts_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "image_cache_sha256": image_hash,
        "geometric_dtype": "float64",
    }
    cache_path = RESULTS / "condition_subspaces.npz"
    if not cache_path.exists():
        texts, runtime = encode_prompts(banks, configuration["model_id"], configuration["revision"])
        arrays = {}
        for condition in CONDITIONS:
            subspace = build_subspace(texts[condition], gallery_mean)
            arrays[f"{condition}_text_features"] = texts[condition]
            for name in ("text_mean", "basis", "singular_values", "numerical_rank", "reflectors"):
                arrays[f"{condition}_{name}"] = getattr(subspace, name)
        with TemporaryDirectory(dir=RESULTS) as tmp:
            path = Path(tmp) / cache_path.name
            np.savez(path, gallery_mean=gallery_mean, configuration=json.dumps(configuration),
                     text_runtime=json.dumps(runtime), **arrays)
            path.replace(cache_path)

    subspaces = {}
    with np.load(cache_path, allow_pickle=False) as stored:
        require(json.loads(stored["configuration"].item()) == configuration,
                "Existing CLAY subspaces belong to a different experiment configuration")
        np.testing.assert_array_equal(stored["gallery_mean"], gallery_mean)
        configuration["text_runtime"] = json.loads(stored["text_runtime"].item())
        configuration["ranks"] = {}
        for condition in CONDITIONS:
            def array(name):
                return stored[f"{condition}_{name}"]

            subspace = Subspace(array("text_mean"), array("basis"), array("singular_values"),
                                int(array("numerical_rank").item()), array("reflectors"))
            text = array("text_features")
            require(text.shape == (len(banks[condition]), EMBEDDING_DIM), f"Invalid {condition} text shape")
            singular = subspace.singular_values
            require(singular.shape == (len(text),) and np.isfinite(singular).all()
                    and np.all(singular >= 0) and np.all(np.diff(singular) <= 0),
                    f"Invalid {condition} singular values")
            cutoff = singular[0] * max(text.shape) * np.finfo(text.dtype).eps
            require(subspace.numerical_rank == np.count_nonzero(singular > cutoff) > 0,
                    f"Invalid {condition} numerical rank")
            validate_subspace(subspace, text, gallery_mean, sample)
            subspaces[condition] = subspace
            configuration["ranks"][condition] = {
                "numerical_rank": subspace.numerical_rank,
                "retained_rank": subspace.basis.shape[1],
            }
    return subspaces, configuration


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def index_rows(rows, fields):
    index = {tuple(str(row[field]) for field in fields): row for row in rows}
    require(len(rows) == len(index), f"Duplicate CSV key for {fields}")
    return index


def expected_random_ap(candidates, positives):
    # At rank j, conditional on a hit, the expected earlier hits are (j-1)(p-1)/(n-1).
    harmonic = sum(1 / j for j in range(1, candidates + 1))
    return (harmonic + (positives - 1) / (candidates - 1) * (candidates - harmonic)) / candidates


def evaluate(scored_pairs, episodes, baseline_episodes):
    metrics, scores = [], []
    for episode in episodes:
        pair_id, condition, episode_id = (episode[key] for key in ("pair_id", "condition", "episode_id"))
        require(episode["instruction"] == INSTRUCTIONS[condition], f"Unexpected instruction for {episode_id}")
        positives = set(episode["positive_object_ids"])
        ranking = scored_pairs[pair_id][condition]
        n = len(ranking)
        require(positives and positives < set(episode["candidate_object_ids"]), f"Invalid labels for {episode_id}")
        baseline = baseline_episodes[episode_id,]
        require(baseline["pair_id"] == pair_id and baseline["condition"] == condition
                and int(baseline["candidate_count"]) == n and int(baseline["positive_count"]) == len(positives),
                f"Step 02 episode differs for {episode_id}")
        ap = average_precision(ranking, positives)
        top1 = int(ranking[0][0] in positives)
        wrong_ap = mean(average_precision(scored_pairs[pair_id][other], positives)
                        for other in CONDITIONS if other != condition)
        id_fields = {"episode_id": episode_id, "pair_id": pair_id, "condition": condition}
        baseline_ap, baseline_top1 = float(baseline["ap"]), int(baseline["top1_hit"])
        metrics.append({
            **id_fields, "ap": ap, "top1_hit": top1, "candidate_count": n, "positive_count": len(positives),
            "baseline_ap": baseline_ap, "baseline_top1_hit": baseline_top1,
            "ap_delta": ap - baseline_ap, "top1_hit_delta": top1 - baseline_top1,
            "wrong_condition_mean_ap": wrong_ap, "correct_minus_wrong_ap": ap - wrong_ap,
            "expected_random_ap": expected_random_ap(n, len(positives)),
        })
        for rank, (obj, similarity) in enumerate(ranking, start=1):
            scores.append({
                **id_fields, **{key: episode[key] for key in
                                ("reference_scene_id", "reference_object_id", "target_scene_id")},
                "target_object_id": obj, "cosine_similarity": similarity, "rank": rank,
                "is_positive": int(obj in positives),
            })
    return metrics, scores


def comparison_metrics(rows):
    result = aggregate(rows)
    ap_deltas = [row["ap_delta"] for row in rows]
    return {
        **result,
        "baseline_mAP": mean(row["baseline_ap"] for row in rows),
        "baseline_top1_hit_rate": mean(row["baseline_top1_hit"] for row in rows),
        "mAP_delta_pp": 100 * mean(ap_deltas),
        "top1_delta_pp": 100 * mean(row["top1_hit_delta"] for row in rows),
        "ap_improved": sum(delta > 1e-12 for delta in ap_deltas),
        "ap_tied": sum(abs(delta) <= 1e-12 for delta in ap_deltas),
        "ap_declined": sum(delta < -1e-12 for delta in ap_deltas),
        "wrong_condition_mAP": mean(row["wrong_condition_mean_ap"] for row in rows),
        "correct_minus_wrong_AP_pp": 100 * mean(row["correct_minus_wrong_ap"] for row in rows),
        "expected_random_mAP": mean(row["expected_random_ap"] for row in rows),
    }


def verify_csv(staged, episodes, baseline_candidates, expected_rows):
    scores = read_csv(staged / "candidate_scores.csv")
    metrics = index_rows(read_csv(staged / "episode_metrics.csv"), ("episode_id",))
    keys = ("episode_id", "target_object_id")
    indexed = index_rows(scores, keys)
    expected = {(episode["episode_id"], str(obj)): int(obj in episode["positive_object_ids"])
                for episode in episodes for obj in episode["candidate_object_ids"]}
    require(len(scores) == expected_rows and indexed.keys() == expected.keys(),
            "Unexpected CLAY candidate coverage")
    require(metrics.keys() == {(episode["episode_id"],) for episode in episodes},
            "Unexpected CLAY episode coverage")
    grouped = defaultdict(list)
    identity = ("pair_id", "condition", "reference_scene_id", "reference_object_id", "target_scene_id")
    for key, row in indexed.items():
        baseline = baseline_candidates[key]
        require(all(row[field] == baseline[field] for field in identity)
                and int(row["is_positive"]) == expected[key] == int(baseline["is_positive"]),
                f"CLAY candidate identity or label differs for {key}")
        grouped[key[0]].append(row)

    for episode_id, rows in grouped.items():
        ranked = sorted(rows, key=lambda row: (-float(row["cosine_similarity"]), int(row["target_object_id"])))
        require([int(row["rank"]) for row in ranked] == list(range(1, len(rows) + 1)),
                f"Invalid rank sequence for {episode_id}")
        similarities = np.array([float(row["cosine_similarity"]) for row in ranked])
        labels = np.array([int(row["is_positive"]) for row in ranked])
        require(np.isfinite(similarities).all() and np.max(np.abs(similarities)) <= 1 + 1e-10,
                f"Invalid conditional scores for {episode_id}")
        # Independently integrate precision times recall increase over score thresholds.
        ap = 0.0
        for threshold in np.unique(similarities):
            at_threshold = similarities == threshold
            predicted = similarities >= threshold
            ap += labels[at_threshold].sum() / labels.sum() * labels[predicted].sum() / predicted.sum()
        metric = metrics[episode_id,]
        require(abs(ap - float(metric["ap"])) <= 1e-12 and labels[0] == int(metric["top1_hit"]),
                f"Metric did not reproduce from saved scores for {episode_id}")


def make_preview(path, scenes, pairs, episodes, rankings, baseline_candidates):
    shown = list(pairs.items())[:4]
    row_height = HEIGHT + 31
    image = Image.new("RGB", (1104, 28 + row_height * len(shown)), "#151b23")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    episode_ids = {(episode["pair_id"], episode["condition"]): episode["episode_id"] for episode in episodes}
    for x, title in ((8, "Marked reference"), (336, "Target candidate IDs"), (664, "Rankings · positives in green")):
        draw.text((x, 5), title, font=font, fill="white")
    for index, (pair_id, pair) in enumerate(shown):
        y = 28 + index * row_height
        rgb, instances = load_scene(PILOT, scenes, pair.reference[0])
        image.paste(overlay(Image.fromarray(rgb), instances == pair.reference[1]), (8, y + 22))
        target, target_ids = load_scene(PILOT, scenes, pair.target_scene_id)
        image.paste(Image.fromarray(target), (336, y + 22))
        draw.text((8, y), f"{pair_id} · {pair.reference[0]} #{pair.reference[1]}", font=small, fill="white")
        draw.text((336, y), pair.target_scene_id, font=small, fill="white")
        ranked_episodes = rankings[pair_id]
        for obj in pair.candidate_ids:
            ys, xs = np.nonzero(target_ids == obj)
            point = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
            draw.text((336 + int(xs[point]), y + 22 + int(ys[point])), str(obj), anchor="mm",
                      font=font, fill="white", stroke_width=2, stroke_fill="black")
        for offset, condition in enumerate(CONDITIONS):
            episode_id = episode_ids[pair_id, condition]
            baseline = {obj: baseline_candidates[episode_id, str(obj)] for obj in pair.candidate_ids}
            ordered = sorted(baseline, key=lambda obj: int(baseline[obj]["rank"]))
            top = y + offset * 84
            draw.text((664, top + 8), condition.title(), font=font, fill="white")
            for line, (label, order) in enumerate((
                ("CLIP cosine", ordered), ("CLAY", [obj for obj, _ in ranked_episodes[condition]]),
            )):
                line_y = top + 31 + 21 * line
                draw.text((664, line_y), label, font=small, fill="#b9c9dc")
                for column, obj in enumerate(order):
                    positive = int(baseline[obj]["is_positive"])
                    draw.text((754 + 29 * column, line_y), str(obj), font=font,
                              fill="#79e5ad" if positive else "white")
    image.save(path)


def run(smoke):
    output = RESULTS / "smoke" if smoke else RESULTS
    scene_paths, manifest, pair_count = read_pilot(PILOT)
    all_pairs = select_pairs(manifest, pair_count, None)
    require(len(all_pairs) == 100 and len(manifest) == 300, "Unexpected Step 01 pilot size")
    features, metadata = load_cache(BASELINE / "features.npz", all_pairs)
    refs = {pair.reference for pair in all_pairs.values()}
    targets = {(pair.target_scene_id, obj) for pair in all_pairs.values() for obj in pair.candidate_ids}
    require(len(features) == 823 and len(refs) == 100 and len(targets) == 723 and refs.isdisjoint(targets),
            "Unexpected Step 02 gallery or reference size")
    gallery = np.stack([features[key] for key in sorted(targets)]).astype(np.float64)
    gallery_mean = normalize(gallery.mean(axis=0), "Gallery mean")
    selected = dict(list(all_pairs.items())[:4]) if smoke else all_pairs
    selected_keys = sorted({pair.reference for pair in selected.values()} | {
        (pair.target_scene_id, obj) for pair in selected.values() for obj in pair.candidate_ids
    })
    vectors = np.stack([features[key] for key in selected_keys]).astype(np.float64)
    output.mkdir(parents=True, exist_ok=True)
    subspaces, configuration = subspaces_for_run(metadata, gallery_mean, gallery[::144])

    rankings = {pair_id: {} for pair_id in selected}
    for condition, subspace in subspaces.items():
        projected = dict(zip(selected_keys, project(vectors, subspace, condition, selected_keys)))
        for pair_id, pair in selected.items():
            rankings[pair_id][condition] = score_pair(projected, pair)

    episodes = [row for row in manifest if row["pair_id"] in selected]
    conditions = {(row["pair_id"], row["condition"]) for row in episodes}
    require(len(episodes) == len(conditions) and conditions == {(pair_id, condition)
            for pair_id in selected for condition in CONDITIONS}, "Unexpected condition coverage")
    baseline_summary = json.loads((BASELINE / "summary.json").read_text(encoding="utf-8"))
    baseline_episodes = index_rows(read_csv(BASELINE / "episode_metrics.csv"), ("episode_id",))
    baseline_candidates = index_rows(read_csv(BASELINE / "candidate_scores.csv"),
                                    ("episode_id", "target_object_id"))
    require(len(baseline_episodes) == 300 and len(baseline_candidates) == 2169
            and baseline_summary["validation"] == "passed"
            and baseline_summary["feature_extraction"] == metadata,
            "Unexpected Step 02 coverage or metadata")
    check_metric_examples()
    metrics, scores = evaluate(rankings, episodes, baseline_episodes)
    summary = {
        "validation": "passed",
        "pairs": len(selected),
        "episodes": len(episodes),
        "candidate_score_rows": len(scores),
        "unique_embeddings": len(features),
        "scored_objects": len(selected_keys),
        "pairs_with_top1_change": sum(len({rank[0][0] for rank in pair.values()}) > 1
                                      for pair in rankings.values()),
        "by_condition": {condition: comparison_metrics([row for row in metrics if row["condition"] == condition])
                         for condition in CONDITIONS},
        "overall": comparison_metrics(metrics),
        "configuration": configuration,
    }
    if not smoke:
        for condition, values in [*summary["by_condition"].items(), ("overall", summary["overall"])]:
            prior = baseline_summary["overall"] if condition == "overall" else baseline_summary["by_condition"][condition]
            np.testing.assert_allclose([values["baseline_mAP"], values["baseline_top1_hit_rate"]],
                                       [prior["mAP"], prior["top1_hit_rate"]], atol=1e-12, rtol=0)

    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        write_csv(staged / "candidate_scores.csv", scores)
        write_csv(staged / "episode_metrics.csv", metrics)
        verify_csv(staged, episodes, baseline_candidates, 102 if smoke else 2169)
        make_preview(staged / "preview.png", scene_paths, selected, episodes, rankings, baseline_candidates)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for name in ("candidate_scores.csv", "episode_metrics.csv", "preview.png", "summary.json"):
            (staged / name).replace(output / name)
    print(f"Validated {len(episodes)} episodes and {len(scores)} CLAY scores in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Score the first four pilot pairs")
    run(parser.parse_args().smoke)
