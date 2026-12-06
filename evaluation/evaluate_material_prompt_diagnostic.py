"""Compare the frozen Step 03 material bank with one appearance-oriented bank."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_preparation.prepare_clevr import HEIGHT, INSTRUCTIONS, overlay, require
from evaluation.evaluate_clay import encode_prompts, expected_random_ap, index_rows, read_csv, verify_csv
from evaluation.evaluate_cosine_baseline import average_precision, check_metric_examples, load_cache, score_pair, write_csv
from feature_extraction.extract_clip_features import PILOT, PROJECT_ROOT, RESULTS as BASELINE, load_scene, read_pilot, select_pairs
from similarity.clay import RANK, Subspace, build_subspace, normalize, project, validate_subspace


ORIGINAL = PROJECT_ROOT / "results" / "clay"
RESULTS = PROJECT_ROOT / "results" / "clay_material_diagnostic"
PROMPTS = PROJECT_ROOT / "text_conditioning" / "material_appearance_prompts.json"
ORIGINAL_PROMPTS = PROJECT_ROOT / "text_conditioning" / "clay_prompts.json"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_subspace(metadata, gallery, sample):
    prompt_bytes = PROMPTS.read_bytes()
    bank = json.loads(prompt_bytes)
    require(set(bank) == {"material"} and len(bank["material"]) == len(set(bank["material"])) == 100,
            "The appearance bank must contain 100 unique material prompts")
    with np.load(ORIGINAL / "condition_subspaces.npz", allow_pickle=False) as source:
        original_config = json.loads(source["configuration"].item())
        gallery_mean = source["gallery_mean"].copy()
    require(original_config["model_id"] == metadata["model_id"]
            and original_config["revision"] == metadata["revision"]
            and original_config["image_cache_sha256"] == digest(BASELINE / "features.npz")
            and original_config["prompts_sha256"] == digest(ORIGINAL_PROMPTS)
            and original_config["gallery_size"] == 723
            and original_config["requested_rank"] == RANK
            and original_config["center_tangents_before_svd"]
            and original_config["geometric_dtype"] == "float64",
            "Step 03 cache does not match the image cache or expected settings")
    np.testing.assert_array_equal(gallery_mean, normalize(gallery.mean(axis=0), "Gallery mean"))
    configuration = {
        "model_id": metadata["model_id"], "revision": metadata["revision"],
        "prompt_source": "Manually authored, post-hoc generic surface appearance descriptions",
        "prompt_count": 100, "prompts_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "image_cache_sha256": digest(BASELINE / "features.npz"),
        "step03_subspaces_sha256": digest(ORIGINAL / "condition_subspaces.npz"),
        "requested_rank": RANK, "gallery_size": len(gallery),
        "gallery_mean_convention": "Exact saved Step 03 normalized mean of 723 target features",
        "geometry_dtype": "float64", "center_tangents_before_svd": True,
    }
    cache_path = RESULTS / "condition_subspace.npz"
    if not cache_path.exists():
        features, runtime = encode_prompts(bank, metadata["model_id"], metadata["revision"])
        text = features["material"]
        subspace = build_subspace(text, gallery_mean)
        with TemporaryDirectory(dir=RESULTS) as tmp:
            path = Path(tmp) / cache_path.name
            np.savez(path, text_features=text, gallery_mean=gallery_mean, text_mean=subspace.text_mean,
                     basis=subspace.basis, singular_values=subspace.singular_values,
                     numerical_rank=subspace.numerical_rank, reflectors=subspace.reflectors,
                     configuration=json.dumps(configuration), text_runtime=json.dumps(runtime))
            path.replace(cache_path)
    with np.load(cache_path, allow_pickle=False) as cached:
        require(json.loads(cached["configuration"].item()) == configuration, "B2 subspace fingerprint mismatch")
        np.testing.assert_array_equal(cached["gallery_mean"], gallery_mean)
        text = cached["text_features"].copy()
        subspace = Subspace(cached["text_mean"].copy(), cached["basis"].copy(),
                            cached["singular_values"].copy(), int(cached["numerical_rank"]),
                            cached["reflectors"].copy())
        runtime = json.loads(cached["text_runtime"].item())
    require(text.shape == (100, 512) and np.isfinite(text).all(), "Invalid B2 text features")
    validate_subspace(subspace, text, gallery_mean, sample)
    configuration.update({"text_runtime": runtime, "numerical_rank": subspace.numerical_rank,
                          "retained_rank": subspace.basis.shape[1]})
    return subspace, configuration


def make_preview(path, scenes, pairs, episode_ids, rankings, b1_candidates):
    row_height = HEIGHT + 31
    image = Image.new("RGB", (1104, 28 + row_height * len(pairs)), "#151b23")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    for x, title in ((8, "Marked reference"), (336, "Target candidate IDs"),
                     (664, "Material rankings · positives in green")):
        draw.text((x, 5), title, font=font, fill="white")
    for index, (pair_id, pair) in enumerate(pairs.items()):
        y = 28 + index * row_height
        rgb, instances = load_scene(PILOT, scenes, pair.reference[0])
        image.paste(overlay(Image.fromarray(rgb), instances == pair.reference[1]), (8, y + 22))
        target, target_ids = load_scene(PILOT, scenes, pair.target_scene_id)
        image.paste(Image.fromarray(target), (336, y + 22))
        draw.text((8, y), f"{pair_id} · {pair.reference[0]} #{pair.reference[1]}", font=small, fill="white")
        draw.text((336, y), pair.target_scene_id, font=small, fill="white")
        for obj in pair.candidate_ids:
            ys, xs = np.nonzero(target_ids == obj)
            center = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
            draw.text((336 + int(xs[center]), y + 22 + int(ys[center])), str(obj), anchor="mm",
                      font=font, fill="white", stroke_width=2, stroke_fill="black")
        episode_id = episode_ids[pair_id]
        original = {obj: b1_candidates[episode_id, str(obj)] for obj in pair.candidate_ids}
        b1_order = sorted(original, key=lambda obj: int(original[obj]["rank"]))
        for line, (label, order) in enumerate((
            ("B1 substance", b1_order), ("B2 appearance", [obj for obj, _ in rankings[pair_id]]),
        )):
            line_y = y + 55 + line * 35
            draw.text((664, line_y), label, font=small, fill="#b9c9dc")
            for column, obj in enumerate(order):
                draw.text((780 + 29 * column, line_y), str(obj), font=font,
                          fill="#79e5ad" if int(original[obj]["is_positive"]) else "white")
    image.save(path)


def run(smoke):
    scenes, manifest, pair_count = read_pilot(PILOT)
    pairs = select_pairs(manifest, pair_count, None)
    features, metadata = load_cache(BASELINE / "features.npz", pairs)
    targets = {(pair.target_scene_id, obj) for pair in pairs.values() for obj in pair.candidate_ids}
    references = {pair.reference for pair in pairs.values()}
    require(len(pairs) == 100 and len(targets) == 723 and len(references) == 100
            and targets.isdisjoint(references) and len(features) == 823, "Unexpected pilot features")
    gallery = np.stack([features[key] for key in sorted(targets)]).astype(np.float64)
    RESULTS.mkdir(parents=True, exist_ok=True)
    subspace, configuration = load_subspace(metadata, gallery, gallery[::144])
    selected = dict(list(pairs.items())[:4]) if smoke else pairs
    keys = sorted({pair.reference for pair in selected.values()} | {
        (pair.target_scene_id, obj) for pair in selected.values() for obj in pair.candidate_ids
    })
    vectors = np.stack([features[key] for key in keys]).astype(np.float64)
    projected = dict(zip(keys, project(vectors, subspace, "material B2", keys)))
    rankings = {pair_id: score_pair(projected, pair) for pair_id, pair in selected.items()}

    episodes = [row for row in manifest if row["pair_id"] in selected and row["condition"] == "material"]
    require(len(episodes) == len(selected) and len({row["pair_id"] for row in episodes}) == len(selected),
            "Invalid material episode coverage")
    b1_summary = json.loads((ORIGINAL / "summary.json").read_text())
    cosine_summary = json.loads((BASELINE / "summary.json").read_text())
    require(b1_summary["validation"] == cosine_summary["validation"] == "passed",
            "Earlier results did not pass validation")
    b1_episodes = index_rows(read_csv(ORIGINAL / "episode_metrics.csv"), ("episode_id",))
    cosine_episodes = index_rows(read_csv(BASELINE / "episode_metrics.csv"), ("episode_id",))
    b1_candidates = index_rows(read_csv(ORIGINAL / "candidate_scores.csv"), ("episode_id", "target_object_id"))
    cosine_candidates = index_rows(read_csv(BASELINE / "candidate_scores.csv"), ("episode_id", "target_object_id"))
    check_metric_examples()
    scores, metrics = [], []
    for episode in episodes:
        episode_id, pair_id = episode["episode_id"], episode["pair_id"]
        require(episode["instruction"] == INSTRUCTIONS["material"], f"Unexpected instruction for {episode_id}")
        positives = set(episode["positive_object_ids"])
        ranking = rankings[pair_id]
        require(positives and positives < set(episode["candidate_object_ids"]), f"Invalid labels for {episode_id}")
        b1, cosine = b1_episodes[episode_id,], cosine_episodes[episode_id,]
        for control in (b1, cosine):
            require(control["pair_id"] == pair_id and control["condition"] == "material"
                    and int(control["candidate_count"]) == len(ranking)
                    and int(control["positive_count"]) == len(positives),
                    f"Control episode differs for {episode_id}")
        ap = average_precision(ranking, positives)
        top1 = int(ranking[0][0] in positives)
        b1_ap, b1_top1 = float(b1["ap"]), int(b1["top1_hit"])
        metrics.append({
            "episode_id": episode_id, "pair_id": pair_id, "condition": "material", "ap": ap,
            "top1_hit": top1, "candidate_count": len(ranking), "positive_count": len(positives),
            "b1_ap": b1_ap, "b1_top1_hit": b1_top1, "cosine_ap": float(cosine["ap"]),
            "cosine_top1_hit": int(cosine["top1_hit"]), "ap_delta_vs_b1": ap - b1_ap,
            "top1_delta_vs_b1": top1 - b1_top1,
        })
        for rank, (obj, similarity) in enumerate(ranking, 1):
            scores.append({
                "episode_id": episode_id, "pair_id": pair_id, "condition": "material",
                **{field: episode[field] for field in ("reference_scene_id", "reference_object_id", "target_scene_id")},
                "target_object_id": obj, "cosine_similarity": similarity, "rank": rank,
                "is_positive": int(obj in positives),
            })

    deltas = np.array([row["ap_delta_vs_b1"] for row in metrics])
    rng = np.random.default_rng(42)
    bootstrap = deltas[rng.integers(0, len(deltas), size=(10000, len(deltas)))].mean(axis=1)
    summary = {
        "validation": "passed", "episodes": len(episodes), "candidate_rows": len(scores),
        "positive_rows": sum(row["is_positive"] for row in scores),
        "negative_rows": sum(1 - row["is_positive"] for row in scores),
        "controls": {
            "random": {"mAP": mean(expected_random_ap(row["candidate_count"], row["positive_count"]) for row in metrics),
                       "top1_hit_rate": mean(row["positive_count"] / row["candidate_count"] for row in metrics)},
            "cosine": {"mAP": mean(row["cosine_ap"] for row in metrics),
                       "top1_hit_rate": mean(row["cosine_top1_hit"] for row in metrics)},
            "b1": {"mAP": mean(row["b1_ap"] for row in metrics),
                   "top1_hit_rate": mean(row["b1_top1_hit"] for row in metrics)},
        },
        "b2": {"mAP": mean(row["ap"] for row in metrics), "top1_hit_rate": mean(row["top1_hit"] for row in metrics)},
        "paired": {
            "mAP_delta_pp": 100 * float(deltas.mean()),
            "top1_delta_pp": 100 * mean(row["top1_delta_vs_b1"] for row in metrics),
            "ap_improved": int((deltas > 1e-12).sum()), "ap_tied": int((np.abs(deltas) <= 1e-12).sum()),
            "ap_declined": int((deltas < -1e-12).sum()),
            "bootstrap_95_percentile_ci_pp": (np.percentile(bootstrap, [2.5, 97.5]) * 100).tolist(),
            "bootstrap_resamples": 10000, "bootstrap_seed": 42, "tie_tolerance": 1e-12,
        },
        "configuration": configuration,
    }
    output = RESULTS / "smoke" if smoke else RESULTS
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        write_csv(staged / "candidate_scores.csv", scores)
        write_csv(staged / "episode_metrics.csv", metrics)
        verify_csv(staged, episodes, b1_candidates, 34 if smoke else 723)
        verify_csv(staged, episodes, cosine_candidates, 34 if smoke else 723)
        require(summary["positive_rows"] == (16 if smoke else 292)
                and summary["negative_rows"] == (18 if smoke else 431), "Unexpected candidate label counts")
        if not smoke:
            for key, prior in (("cosine", cosine_summary["by_condition"]["material"]),
                               ("b1", b1_summary["by_condition"]["material"])):
                np.testing.assert_allclose(
                    [summary["controls"][key]["mAP"], summary["controls"][key]["top1_hit_rate"]],
                    [prior["mAP"], prior["top1_hit_rate"]], atol=1e-12, rtol=0,
                )
        make_preview(staged / "preview.png", scenes, selected,
                     {episode["pair_id"]: episode["episode_id"] for episode in episodes}, rankings, b1_candidates)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for name in ("candidate_scores.csv", "episode_metrics.csv", "preview.png", "summary.json"):
            (staged / name).replace(output / name)
    print(f"Validated {len(episodes)} material episodes and {len(scores)} candidate scores in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Score the first four pilot pairs")
    run(parser.parse_args().smoke)
