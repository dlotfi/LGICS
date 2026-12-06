"""Score, calibrate, freeze and evaluate segmentation on shared discovered regions."""

import argparse
import csv
import hashlib
import json
import time
import zipfile
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score

from data_preparation.prepare_clevr import INSTRUCTIONS, load_png, overlay, read_jsonl, require, save_png
from data_preparation.segmentation_inputs import DEV, ROOT
from evaluation.evaluate_cosine_baseline import write_csv
from feature_extraction.extract_clip_features import MODEL_ID, PILOT, PROJECT_ROOT, REVISION, validate_embeddings
from feature_extraction.extract_cluster_clip_features import load_partition
from region_discovery.discover_dinov3_clusters import digest, split_inputs
from similarity.clay import RANK, Subspace, householder_alignment, normalize, project, validate_subspace


CONDITIONS = tuple(INSTRUCTIONS)
METHODS = ("cosine", "clay")
METRICS = ("pixel_ap", "iou", "dice")
GRID = np.arange(-100, 101) / 100


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_banks(gallery_mean, sample):
    sources = (
        ("color", "clay", "condition_subspaces.npz", "clay_prompts.json", "color_"),
        ("shape", "clay", "condition_subspaces.npz", "clay_prompts.json", "shape_"),
        ("material", "clay_material_diagnostic", "condition_subspace.npz", "material_appearance_prompts.json", ""),
    )
    banks, arrays, provenance = {}, {"gallery_mean": gallery_mean}, {}
    for condition, source, filename, prompts, prefix in sources:
        path = PROJECT_ROOT / "results" / source / filename
        prompt_path = PROJECT_ROOT / "text_conditioning" / prompts
        with np.load(path, allow_pickle=False) as archive:
            config = json.loads(archive["configuration"].item())
            prompt_hash = digest(prompt_path)
            require(prompt_hash == config["prompts_sha256"], f"Frozen prompt bank changed for {condition}")
            require((config["model_id"], config["revision"], config["requested_rank"])
                    == (MODEL_ID, REVISION, RANK) and config["center_tangents_before_svd"],
                    f"Incompatible text subspace for {condition}")
            data = {field: archive[prefix + field] for field in
                    ("text_mean", "basis", "singular_values", "numerical_rank", "text_features")}
        reflectors = householder_alignment(gallery_mean, data["text_mean"])
        subspace = Subspace(data["text_mean"], data["basis"], data["singular_values"],
                            int(data["numerical_rank"].item()), reflectors)
        require(subspace.basis.shape == (512, 50) and subspace.numerical_rank >= 50,
                f"Expected a rank 50 saved basis for {condition}")
        validate_subspace(subspace, data["text_features"], gallery_mean, sample)
        banks[condition] = subspace
        arrays.update({f"{condition}_{field}": value for field, value in data.items()})
        arrays[f"{condition}_reflectors"] = reflectors
        provenance[condition] = {"prompts_sha256": prompt_hash, "subspace_sha256": digest(path),
                                 "numerical_rank": subspace.numerical_rank, "retained_rank": RANK}
    return banks, arrays, provenance


def score(root, split):
    started = time.monotonic()
    pairs, manifest = split_inputs(root, split)
    output = root / split
    cluster_path = output / "cluster_index.json"
    index = json.loads(cluster_path.read_text())["targets"]
    feature_path = output / "features.npz"
    with np.load(feature_path, allow_pickle=False) as cache:
        keys = list(zip(cache["roles"].tolist(), cache["scene_ids"].tolist(), cache["region_ids"].tolist()))
        features = cache["embeddings"]
        meta = json.loads(cache["metadata"].item())
    validate_embeddings(features, keys)
    require(meta["manifest_sha256"] == digest(manifest) and meta["cluster_index_sha256"] == digest(cluster_path)
            and (meta["model_id"], meta["revision"]) == (MODEL_ID, REVISION), "Incompatible region feature cache")
    expected = {("reference", pair["reference_scene_id"], pair["reference_object_id"]) for pair in pairs}
    expected.update(("cluster", scene, row["id"]) for scene, entry in index.items() for row in entry["regions"])
    require(set(keys) == expected, "Unexpected region feature coverage")
    gallery = features[[role == "cluster" for role, _, _ in keys]].astype(np.float64)
    gallery_mean = normalize(gallery.mean(axis=0), "Gallery mean")
    banks, arrays, provenance = load_banks(gallery_mean, gallery[::max(1, len(gallery) // 6)])
    projected = {condition: dict(zip(keys, project(features.astype(np.float64), subspace, condition, keys)))
                 for condition, subspace in banks.items()}
    ordinary = dict(zip(keys, features))
    rows = []
    for pair in pairs:
        target = pair["target_scene_id"]
        ref = ("reference", pair["reference_scene_id"], pair["reference_object_id"])
        candidates = [("cluster", target, entry["id"]) for entry in index[target]["regions"]]
        cosine = np.stack([ordinary[key] for key in candidates]) @ ordinary[ref]
        conditional = {condition: np.stack([space[key] for key in candidates]) @ space[ref]
                       for condition, space in projected.items()}
        for i, key in enumerate(candidates):
            entry = {"cosine": float(cosine[i]), **{condition: float(values[i]) for condition, values in conditional.items()}}
            require(all(np.isfinite(value) and abs(value) <= 1 + 1e-6 for value in entry.values()), "Invalid scores")
            rows.append({"pair_id": pair["pair_id"], "target_scene_id": target, "cluster_id": key[2], **entry})
    write_csv(output / "cluster_scores.csv", rows)
    np.savez(output / "condition_subspaces.npz", **arrays, provenance=json.dumps(provenance))
    write_json(output / "scoring.json", {
        "banks": provenance, "gallery_clusters": len(gallery), "feature_sha256": digest(feature_path),
        "gallery_convention": "One normalized mean across each split's unique target clusters",
        "runtime_seconds": time.monotonic() - started,
    })
    print(f"{split}: scored {len(gallery)} clusters for {len(pairs)} pairs")


def load_scores(output, pairs):
    index = json.loads((output / "cluster_index.json").read_text())["targets"]
    rows = {}
    for row in read_csv(output / "cluster_scores.csv"):
        key = (row["pair_id"], row["target_scene_id"], int(row["cluster_id"]))
        require(key not in rows, f"Repeated score for {key}")
        rows[key] = [float(row[field]) for field in ("cosine", *CONDITIONS)]
    found = {}
    for pair in pairs:
        pair_id, scene = pair["pair_id"], pair["target_scene_id"]
        labels = load_partition(output, index, scene)
        scores = np.array([rows.pop((pair_id, scene, entry["id"])) for entry in index[scene]["regions"]])
        require(np.isfinite(scores).all() and np.max(np.abs(scores)) <= 1 + 1e-6, "Invalid stored scores")
        found[pair_id] = (labels - 1, scores)
    require(not rows, "Unexpected score rows")
    return found


def scores_for(scores, condition):
    return scores[:, [0, 1 + CONDITIONS.index(condition)]].T


def label_paths(split, pairs):
    directory = DEV if split == "dev" else PILOT
    path = directory / "episodes.jsonl"
    expected = {episode: (pair["pair_id"], condition) for pair in pairs
                for condition, episode in pair["episodes"].items()}
    labels = {}
    for row in read_jsonl(path):
        episode = row["episode_id"]
        require(episode not in labels and expected.pop(episode) == (row["pair_id"], row["condition"]),
                f"Unexpected episode identity for {episode}")
        labels[episode] = directory / row["ground_truth_mask_path"]
    require(not expected, "Missing ground truth")
    return labels


def cluster_counts(labels, truth, n):
    return np.bincount(labels.ravel(), minlength=n), np.bincount(labels[truth], minlength=n)


def oracle_iou(area, positive):
    order = np.argsort(-(positive / area), kind="stable")
    tp = np.cumsum(positive[order])
    return float(np.max(tp / (positive.sum() + np.cumsum(area[order]) - tp), initial=0))


def oracle_self_check():
    area = np.array([19, 17, 15, 11, 6])
    positive = np.array([7, 0, 15, 2, 4])
    expected = 0.0
    for subset in product((False, True), repeat=len(area)):
        mask = np.array(subset)
        tp = positive[mask].sum()
        expected = max(expected, tp / (positive.sum() + area[mask].sum() - tp))
    np.testing.assert_equal(oracle_iou(area, positive), expected)


def calibrate(root):
    output = root / "dev"
    pairs, _ = split_inputs(root, "dev")
    require(len(pairs) == 20, "Expected 20 development pairs")
    cached = load_scores(output, pairs)
    truth_paths = label_paths("dev", pairs)
    total = np.zeros((2, len(GRID) + 1))
    for pair in pairs:
        labels, scores = cached[pair["pair_id"]]
        for condition, episode in pair["episodes"].items():
            truth = load_png(truth_paths[episode], "L") > 0
            area, positive = cluster_counts(labels, truth, len(scores))
            accept = scores_for(scores, condition)[:, None, :] >= GRID[None, :, None]
            tp = accept @ positive
            total[:, :-1] += tp / (truth.sum() + accept @ area - tp)
    total /= len(truth_paths)
    rows, thresholds = [], {}
    for method, curve in zip(METHODS, total):
        # Grid is ascending, with accept-none last (higher than every numeric threshold).
        best = int(np.flatnonzero(curve == curve.max())[-1])
        thresholds[method] = {"threshold": float(GRID[best]) if best < len(GRID) else None,
                              "development_miou": float(curve[best])}
        for index, value in enumerate(curve):
            rows.append({"method": method, "threshold": float(GRID[index]) if index < len(GRID) else "accept-none",
                         "development_miou": float(value), "chosen": index == best})
    write_csv(root / "threshold_calibration.csv", rows)
    write_json(root / "thresholds.json", thresholds)
    config = {
        "thresholds": thresholds, "thresholds_sha256": digest(root / "thresholds.json"),
        "threshold_calibration_sha256": digest(root / "threshold_calibration.csv"),
        "inference_manifest_sha256": {split: digest(split_inputs(root, split)[1]) for split in ("dev", "evaluation")},
        "label_manifest_sha256": {"dev": digest(DEV / "episodes.jsonl"), "evaluation": digest(PILOT / "episodes.jsonl")},
        "discovery": {key: value for key, value in json.loads((output / "cluster_index.json").read_text()).items()
                      if key not in {"targets", "runtime_seconds", "manifest_sha256"}},
        "features": json.loads((output / "scoring.json").read_text()),
        "text_rank": RANK, "clay_geometry": "float64", "threshold_rule": "score >= threshold",
    }
    write_json(root / "config.json", config)
    print("Frozen development thresholds:", thresholds)


def prediction_digest(output):
    files = sorted((output / "predictions").glob("*/*.png"))
    checksum = hashlib.sha256()
    for path in files:
        checksum.update(str(path.relative_to(output)).encode())
        checksum.update(digest(path).encode())
    return len(files), checksum.hexdigest()


def predict(root, split):
    output = root / split
    pairs, manifest = split_inputs(root, split)
    config = json.loads((root / "config.json").read_text())
    require(config["thresholds_sha256"] == digest(root / "thresholds.json")
            and config["threshold_calibration_sha256"] == digest(root / "threshold_calibration.csv")
            and config["inference_manifest_sha256"][split] == digest(manifest), "Frozen configuration changed")
    cached = load_scores(output, pairs)
    for method in METHODS:
        (output / "predictions" / method).mkdir(parents=True, exist_ok=True)
    for pair in pairs:
        labels, scores = cached[pair["pair_id"]]
        for condition, episode in pair["episodes"].items():
            for method, values in zip(METHODS, scores_for(scores, condition)):
                threshold = config["thresholds"][method]["threshold"]
                accepted = np.zeros(len(values), dtype=bool) if threshold is None else values >= threshold
                save_png(accepted[labels].astype(np.uint8), output / "predictions" / method / f"{episode}.png")
    count, checksum = prediction_digest(output)
    require(count == 6 * len(pairs), "Incorrect prediction count")
    write_json(output / "frozen.json", {
        "predictions": count, "prediction_sha256": checksum, "config_sha256": digest(root / "config.json"),
        "scores_sha256": digest(output / "cluster_scores.csv"),
    })
    print(f"{split}: saved and froze {count} binary masks")


def pixel_ap(scores, area, positive):
    # Each cluster contributes exactly its number of original-resolution pixels.
    _, groups = np.unique(scores, return_inverse=True)
    tied_area = np.bincount(groups, weights=area)[::-1]
    tied_positive = np.bincount(groups, weights=positive)[::-1]
    return float(np.sum(tied_positive * np.cumsum(tied_positive) / np.cumsum(tied_area)) / positive.sum())


def method_metrics(rows, method):
    return {**{metric: float(np.mean([row[f"{method}_{metric}"] for row in rows])) for metric in METRICS},
            "empty_mask_frequency": float(np.mean([row[f"{method}_empty"] for row in rows]))}


def summarize(rows, split, info):
    pairs = sorted({row["pair_id"] for row in rows})
    indexed = {(row["pair_id"], row["condition"]): row for row in rows}
    require(len(indexed) == len(rows) == 3 * len(pairs), "Incomplete metric table")
    if split == "evaluation":
        rng = np.random.default_rng(42)
        draws = rng.integers(len(pairs), size=(10000, len(pairs)))
        differences = np.array([[[indexed[pair, cond][f"delta_{metric}"] for metric in METRICS]
                                 for cond in CONDITIONS] for pair in pairs])
        resampled = differences[draws].mean(axis=1)
        boot = np.concatenate((resampled, resampled.mean(axis=1, keepdims=True)), axis=1)
        ci = np.percentile(100 * boot, [2.5, 97.5], axis=0)

    tables = {}
    for i, cond in enumerate((*CONDITIONS, "overall")):
        chosen = rows if cond == "overall" else [row for row in rows if row["condition"] == cond]
        cosine, clay = (method_metrics(chosen, method) for method in METHODS)
        oracle = float(np.mean([row["oracle_iou"] for row in chosen]))
        tables[cond] = {
            "episodes": len(chosen), "cosine": cosine, "clay": clay,
            "mean_foreground_prevalence": float(np.mean([row["foreground_prevalence"] for row in chosen])),
            "oracle_iou": oracle, "oracle_gap_pp": {method: 100 * (oracle - metrics["iou"])
                                                   for method, metrics in zip(METHODS, (cosine, clay))},
            "correct_minus_mean_wrong_ap_pp": 100 * float(np.mean([row["conditioning_gap"] for row in chosen])),
            "clay_minus_cosine_pp": {metric: 100 * float(np.mean([row[f"delta_{metric}"] for row in chosen]))
                                     for metric in METRICS},
        }
        for metric in ("pixel_ap", "iou"):
            delta = np.array([row[f"delta_{metric}"] for row in chosen])
            tables[cond][f"{metric}_counts"] = {
                "improved": int((delta > 1e-12).sum()), "tied": int((np.abs(delta) <= 1e-12).sum()),
                "declined": int((delta < -1e-12).sum()),
            }
        if split == "evaluation":
            tables[cond]["paired_95_ci_pp"] = {metric: ci[:, i, j].tolist() for j, metric in enumerate(METRICS)}
    info.update({
        "pairs": len(pairs), "episodes": len(rows), "metrics": tables,
        "conditioning_matrix": {truth: {bank: float(np.mean([indexed[pair, truth][f"clay_ap_using_{bank}"]
                                                             for pair in pairs])) for bank in CONDITIONS}
                                for truth in CONDITIONS},
    })
    if split == "evaluation":
        info["bootstrap"] = {"resamples": 10000, "seed": 42, "unit": "pair", "paired": True,
                             "interpretation": "Conditional on the pilot, frozen banks and gallery alignment"}
    return info


def make_preview(path, pairs, cached, truth_paths, output):
    width, height, gap, header = 144, 108, 6, 43
    panel = Image.new("RGB", (12 * (width + gap) + gap, header + 4 * (height + 23)), "#151b23")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=13)
    titles = ["Reference", "Target", "DINOv3 regions"] + ["Ground truth", "Cosine", "CLAY"] * 3
    for i, title in enumerate(titles):
        x = gap + i * (width + gap)
        draw.text((x, 20), title, font=font, fill="white")
        if i >= 3 and i % 3 == 0:
            draw.text((x, 3), CONDITIONS[i // 3 - 1].title(), font=font, fill="#9fd3f2")
    palette = np.random.default_rng(4).integers(35, 241, (65536, 3), dtype=np.uint8)
    for row, pair in enumerate(pairs[:4]):
        pair_id = pair["pair_id"]
        rgb = load_png(Path(pair["reference_image"]), "RGB")
        reference = load_png(Path(pair["reference_mask"]), "L") > 0
        outlined = overlay(Image.fromarray(rgb), reference)
        np.testing.assert_array_equal(np.array(outlined)[reference], rgb[reference])
        target = load_png(Path(pair["target_image"]), "RGB")
        labels, _ = cached[pair_id]
        images = [outlined, Image.fromarray(target), Image.fromarray(palette[labels])]
        for cond in CONDITIONS:
            episode = pair["episodes"][cond]
            masks = [load_png(truth_paths[episode], "L")] + [
                load_png(output / "predictions" / method / f"{episode}.png", "L") * 255 for method in METHODS
            ]
            images.extend(Image.fromarray(mask).convert("RGB") for mask in masks)
        y = header + row * (height + 23)
        for i, image in enumerate(images):
            panel.paste(image.resize((width, height), Image.Resampling.NEAREST), (gap + i * (width + gap), y))
        draw.text((gap, y + height + 3), pair_id, font=font, fill="white")
    panel.save(path)


def evaluate(root, split):
    started = time.monotonic()
    output = root / split
    pairs, _ = split_inputs(root, split)
    frozen = json.loads((output / "frozen.json").read_text())
    count, checksum = prediction_digest(output)
    require(count == frozen["predictions"] == 6 * len(pairs) and checksum == frozen["prediction_sha256"]
            and frozen["config_sha256"] == digest(root / "config.json")
            and frozen["scores_sha256"] == digest(output / "cluster_scores.csv"), "Frozen predictions or scores changed")
    config = json.loads((root / "config.json").read_text())
    require(config["label_manifest_sha256"][split]
            == digest((DEV if split == "dev" else PILOT) / "episodes.jsonl"), "Label manifest changed")
    cached = load_scores(output, pairs)
    truth_paths = label_paths(split, pairs)
    oracle_self_check()
    rows = []
    for pair in pairs:
        labels, scores = cached[pair["pair_id"]]
        baseline_pred = None
        for cond, episode in pair["episodes"].items():
            truth = load_png(truth_paths[episode], "L") > 0
            require(truth.any(), f"Empty ground truth for {episode}")
            area, positive = cluster_counts(labels, truth, len(scores))
            oracle = oracle_iou(area, positive)
            row = {"pair_id": pair["pair_id"], "episode_id": episode, "condition": cond,
                   "foreground_prevalence": float(truth.mean()), "oracle_iou": oracle}
            aps = {}
            for j, label in enumerate(("cosine", *CONDITIONS)):
                column = scores[:, j]
                ap = pixel_ap(column, area, positive)
                independent = average_precision_score(truth.ravel(), column[labels].ravel())
                np.testing.assert_allclose(ap, independent, rtol=0, atol=1e-12)
                aps[label] = ap
            for method, values in zip(METHODS, scores_for(scores, cond)):
                path = output / "predictions" / method / f"{episode}.png"
                raw = load_png(path, "L")
                require(np.isin(raw, [0, 1]).all(), f"Nonbinary prediction for {episode}")
                prediction = raw.astype(bool)
                threshold = config["thresholds"][method]["threshold"]
                expected = np.zeros_like(truth) if threshold is None else values[labels] >= threshold
                np.testing.assert_array_equal(prediction, expected)
                tp = np.count_nonzero(prediction & truth)
                iou = tp / np.count_nonzero(prediction | truth)
                accepted = np.bincount(labels[prediction], minlength=len(scores)) > 0
                cluster_tp = positive[accepted].sum()
                cluster_area = area[accepted].sum()
                dice = 2 * tp / (prediction.sum() + truth.sum())
                require(abs(iou - cluster_tp / (truth.sum() + cluster_area - cluster_tp)) <= 1e-12
                        and abs(dice - 2 * cluster_tp / (truth.sum() + cluster_area)) <= 1e-12
                        and iou <= oracle + 1e-12, "Invalid IoU or oracle bound")
                row.update({f"{method}_pixel_ap": aps["cosine" if method == "cosine" else cond],
                            f"{method}_iou": iou, f"{method}_dice": dice,
                            f"{method}_empty": int(not prediction.any())})
                if method == "cosine":
                    if baseline_pred is not None:
                        np.testing.assert_array_equal(prediction, baseline_pred)
                    baseline_pred = prediction
            row.update({f"delta_{metric}": row[f"clay_{metric}"] - row[f"cosine_{metric}"] for metric in METRICS})
            row.update({f"clay_ap_using_{bank}": aps[bank] for bank in CONDITIONS})
            row["conditioning_gap"] = aps[cond] - sum(aps[bank] for bank in CONDITIONS if bank != cond) / 2
            rows.append(row)
    expected_count = 60 if split == "dev" else 300
    require(len(rows) == len({row["episode_id"] for row in rows}) == expected_count, "Invalid episode coverage")
    write_csv(output / "episode_metrics.csv", rows)
    discovery = json.loads((output / "cluster_index.json").read_text())
    extraction = json.loads((output / "scoring.json").read_text())
    with np.load(output / "features.npz", allow_pickle=False) as archive:
        feature_runtime = json.loads(archive["metadata"].item())["runtime_seconds"]
    cluster_sizes = [len(entry["regions"]) for entry in discovery["targets"].values()]
    summary = summarize(rows, split, {
        "validation": "passed", "clusters": {"total": sum(cluster_sizes), "mean": float(np.mean(cluster_sizes)),
                                             "min": min(cluster_sizes), "max": max(cluster_sizes),
                                             "lost": sum(len(entry["lost_patch_labels"])
                                                         for entry in discovery["targets"].values())},
        "scoring": extraction,
        "runtime_seconds": {"discovery": discovery["runtime_seconds"],
                            "feature_extraction": feature_runtime,
                            "scoring": extraction["runtime_seconds"], "evaluation": time.monotonic() - started},
    })
    # Round-trip the saved metrics and recompute paired statistics.
    on_disk = [{key: value if key in {"pair_id", "episode_id", "condition"} else float(value)
                for key, value in row.items()} for row in read_csv(output / "episode_metrics.csv")]
    reconstructed = summarize(on_disk, split, {})
    require(reconstructed["metrics"] == summary["metrics"], "Saved metrics do not reproduce the summary")
    if split == "dev":
        for method in METHODS:
            np.testing.assert_allclose(summary["metrics"]["overall"][method]["iou"],
                                       config["thresholds"][method]["development_miou"], atol=1e-12, rtol=0)
    write_json(output / "summary.json", summary)
    if split == "evaluation":
        make_preview(root / "preview.png", pairs, cached, truth_paths, output)
        with np.load(root / "dev/condition_subspaces.npz", allow_pickle=False) as dev, np.load(
            output / "condition_subspaces.npz", allow_pickle=False
        ) as test:
            mean_cosine = float(dev["gallery_mean"] @ test["gallery_mean"])
        write_json(root / "summary.json", {
            "validation": "passed", "primary_metric": "episode pixel AP over every original pixel",
            "configuration": config, "gallery_mean_cosine_between_splits": mean_cosine,
            "development": json.loads((root / "dev/summary.json").read_text()), "evaluation": summary,
        })
        with zipfile.ZipFile(root / "report.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("config.json", "summary.json", "thresholds.json", "threshold_calibration.csv",
                         "preview.png", "dev/episode_metrics.csv", "dev/cluster_scores.csv",
                         "evaluation/episode_metrics.csv", "evaluation/cluster_scores.csv"):
                archive.write(root / name, name)
    print(f"{split}: validated {len(rows)} episodes and {count} predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "calibrate", "predict", "report"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=("smoke", "dev", "evaluation"), default="dev")
    args = parser.parse_args()
    if args.stage == "calibrate":
        calibrate(args.root)
    else:
        require(args.split != "smoke" or args.stage == "score", "Smoke only checks scoring and geometry")
        {"score": score, "predict": predict, "report": evaluate}[args.stage](args.root, args.split)
