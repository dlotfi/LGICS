"""Evaluate instruction switches using the frozen Step 04 evaluation artifacts."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from data_preparation.prepare_clevr import load_png, mask_geometry, read_jsonl, require, save_png
from evaluation.evaluate_conditional_segmentation import (
    CONDITIONS, PILOT, ROOT, cluster_counts, digest, load_scores, pixel_ap, prediction_digest,
    read_csv, split_inputs, write_json,
)
from evaluation.evaluate_cosine_baseline import average_precision, rank_candidates, write_csv

BANKS = ("none", *CONDITIONS)
SWITCHES = tuple(combinations(CONDITIONS, 2))
SCHEMES = ("majority", "two_thirds", "high_confidence")
TRANSITIONS = ("deselect", "select", "retain", "reject")
# Lookup index is 2 * initial + final, in the order 00, 01, 10, 11.
TRANSITION_CODES = np.array([3, 1, 0, 2])
METHODS = ("clay", "none")
OUTPUT = ROOT.parent / "instruction_switching"


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def relevance(area, positive):
    above_two_thirds = 3 * positive >= 2 * area
    return {
        "majority": (2 * positive >= area).astype(int),
        "two_thirds": above_two_thirds.astype(int),
        "high_confidence": np.where(above_two_thirds, 1, np.where(3 * positive <= area, 0, -1)),
    }


def selection_metrics(tp, fp, fn):
    return {
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def cluster_metrics(labels, ranking, selected):
    eligible = {i for i, label in enumerate(labels, 1) if label >= 0}
    positives = {i for i, label in enumerate(labels, 1) if label == 1}
    negatives = eligible - positives
    chosen = selected & eligible
    tp, fp, fn, tn = map(len, (chosen & positives, chosen & negatives, positives - chosen, negatives - chosen))
    ranking = [(i, s) for i, s in ranking if i in eligible]
    top_tie = sum(score == ranking[0][1] for _, score in ranking)
    return {
        "eligible": len(eligible), "excluded": len(labels) - len(eligible),
        "positive": len(positives), "negative": len(negatives),
        "prevalence": ratio(len(positives), len(eligible)),
        "ap": average_precision(ranking, positives) if positives else None,
        "top1": int(ranking[0][0] in positives) if positives else None,
        "top_score_tie": int(top_tie > 1), "top_score_tied_candidates": top_tie if top_tie > 1 else 0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        **selection_metrics(tp, fp, fn),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2 if positives and negatives else None,
        "empty_selection": int(not selected), "empty_eligible_selection": int(not chosen),
    }


def changes(a, b, pick_a, pick_b):
    fields = {}
    for direction, expected, actual in (
        ("addition", ~a & b, ~pick_a & pick_b), ("removal", a & ~b, pick_a & ~pick_b),
    ):
        tp = int(np.count_nonzero(expected & actual))
        n_expected, n_actual = int(expected.sum()), int(actual.sum())
        fields.update({f"{direction}_{key}": value for key, value in {
            "expected": n_expected, "actual": n_actual, "tp": tp,
            **selection_metrics(tp, n_actual - tp, n_expected - tp),
        }.items()})
    return fields


def transition_matrix(a, b, pick_a, pick_b):
    expected = TRANSITION_CODES[2 * a.astype(int) + b]
    observed = TRANSITION_CODES[2 * pick_a.astype(int) + pick_b]
    return np.bincount(4 * expected + observed, minlength=16).reshape(4, 4)


def reversals(a, b, score_a, score_b):
    only_a, only_b = a & ~b, ~a & b
    sa = score_a[only_a, None]
    sb = score_b[only_b]
    a_wins = sa > score_a[only_b]
    b_wins = sb > score_b[only_a, None]
    n = a_wins.size
    return {
        "a_only": int(only_a.sum()), "b_only": int(only_b.sum()), "competing_pairs": n,
        "a_correct_preference": ratio(a_wins.sum(), n), "b_correct_preference": ratio(b_wins.sum(), n),
        "strict_reversal": ratio((a_wins & b_wins).sum(), n),
        "a_score_ties": int((sa == score_a[only_b]).sum()),
        "b_score_ties": int((sb == score_b[only_a, None]).sum()),
    }


def switch_metrics(a, b, pick_a, pick_b, score_a, score_b):
    eligible = (a >= 0) & (b >= 0)
    ra, rb = a[eligible] == 1, b[eligible] == 1
    sa, sb = pick_a[eligible], pick_b[eligible]
    matrix = transition_matrix(ra, rb, sa, sb)
    return {
        "eligible": int(eligible.sum()), "excluded": int((~eligible).sum()),
        **{f"expected_{expected}_observed_{observed}": int(matrix[i, j])
           for i, expected in enumerate(TRANSITIONS) for j, observed in enumerate(TRANSITIONS)},
        **changes(ra, rb, sa, sb),
        "deselect_final_state_only": int((ra & ~rb & ~sb).sum()),
        "select_final_state_only": int((~ra & rb & sb).sum()),
        "any_change": int(np.any(pick_a != pick_b)),
        "both_empty": int(not (pick_a | pick_b).any()),
        "jaccard": ratio((pick_a & pick_b).sum(), (pick_a | pick_b).sum()) if (pick_a | pick_b).any() else 1.0,
        **reversals(ra, rb, score_a[eligible], score_b[eligible]),
    }


def source_fingerprints(paths):
    return {str(path.relative_to(ROOT.parents[1])): digest(path) for path in sorted(set(paths))}


def frozen_inputs(output, smoke):
    pairs, manifest = split_inputs(ROOT, "evaluation")
    source = ROOT / "evaluation"
    config_path, thresholds_path = ROOT / "config.json", ROOT / "thresholds.json"
    config = json.loads(config_path.read_text())
    thresholds = json.loads(thresholds_path.read_text())
    frozen = json.loads((source / "frozen.json").read_text())
    scoring = json.loads((source / "scoring.json").read_text())
    index_path = source / "cluster_index.json"
    partition = json.loads(index_path.read_text())
    index = partition["targets"]
    require(len(pairs) == len(index) == len({p["pair_id"] for p in pairs}) == 100
            and set(index) == {p["target_scene_id"] for p in pairs}
            and all(set(pair["episodes"]) == set(CONDITIONS) for pair in pairs),
            "Step 04 evaluation inference coverage changed")
    require(digest(manifest) == config["inference_manifest_sha256"]["evaluation"] == partition["manifest_sha256"]
            and digest(config_path) == frozen["config_sha256"]
            and digest(thresholds_path) == config["thresholds_sha256"]
            and digest(ROOT / "threshold_calibration.csv") == config["threshold_calibration_sha256"]
            and thresholds == config["thresholds"]
            and digest(source / "cluster_scores.csv") == frozen["scores_sha256"]
            and digest(source / "features.npz") == scoring["feature_sha256"],
            "Frozen input provenance does not match Step 04")
    require(prediction_digest(source) == (600, frozen["prediction_sha256"]) and frozen["predictions"] == 600,
            "Saved prediction coverage or digest changed")
    threshold = [thresholds["cosine"]["threshold"]] + [thresholds["clay"]["threshold"]] * 3
    require(threshold == [0.88, 0.32, 0.32, 0.32], "Unexpected published Step 04 thresholds")
    sources = [manifest, config_path, thresholds_path, ROOT / "threshold_calibration.csv", index_path]
    sources += [source / name for name in ("cluster_scores.csv", "features.npz", "condition_subspaces.npz",
                                            "scoring.json", "frozen.json", "episode_metrics.csv")]
    sources += [source / entry["map"] for entry in index.values()]
    sources += sorted((source / "predictions").glob("*/*.png"))
    sources += [Path(p[field]) for p in pairs for field in ("reference_image", "target_image", "reference_mask")]
    project = ROOT.parents[1]
    bank_files = {
        "color": ("clay_prompts.json", ROOT.parent / "clay" / "condition_subspaces.npz"),
        "shape": ("clay_prompts.json", ROOT.parent / "clay" / "condition_subspaces.npz"),
        "material": ("material_appearance_prompts.json",
                     ROOT.parent / "clay_material_diagnostic" / "condition_subspace.npz"),
    }
    for criterion, (prompt, subspace) in bank_files.items():
        prompt_path = project / "text_conditioning" / prompt
        bank = scoring["banks"][criterion]
        require(digest(prompt_path) == bank["prompts_sha256"] and digest(subspace) == bank["subspace_sha256"],
                f"Frozen {criterion} bank changed")
        sources.extend((prompt_path, subspace))
    before = source_fingerprints(sources)
    with np.load(source / "features.npz", allow_pickle=False) as features:
        metadata = json.loads(features["metadata"].item())
        actual = list(zip(features["roles"].tolist(), features["scene_ids"].tolist(),
                          features["region_ids"].tolist()))
    expected = {("reference", p["reference_scene_id"], p["reference_object_id"]) for p in pairs}
    expected.update(("cluster", scene, row["id"]) for scene, entry in index.items() for row in entry["regions"])
    require(len(actual) == len(expected) == 2893 and set(actual) == expected
            and metadata["manifest_sha256"] == digest(manifest)
            and metadata["cluster_index_sha256"] == digest(index_path),
            "Frozen feature keys do not match partition and inference manifest")

    cached = load_scores(source, pairs)
    require(sum(len(scores) for _, scores in cached.values()) == scoring["gallery_clusters"] == 2793,
            "Full-gallery score coverage changed")
    output.mkdir(parents=True, exist_ok=True)
    mask_dir = output / "predictions"
    mask_dir.mkdir(exist_ok=True)
    pairs = pairs[:4] if smoke else pairs
    predictions = {}
    ledger = []
    for pair in pairs:
        pair_id, scene = pair["pair_id"], pair["target_scene_id"]
        labels, scores = cached[pair_id]
        for region in index[scene]["regions"]:
            require(mask_geometry(labels == region["id"] - 1) == (region["area"], region["bbox"]),
                    f"Region geometry changed for {pair_id}/{region['id']}")
        picks = scores >= threshold
        masks = picks[labels]
        predictions[pair_id] = (picks, masks)
        for j, bank in enumerate(BANKS):
            mask_file = mask_dir / f"{pair_id}_{bank}.png"
            save_png(masks[:, :, j].astype(np.uint8), mask_file)
            ledger.append({"pair_id": pair_id, "conditioning": bank,
                           "selected_cluster_ids": (np.flatnonzero(picks[:, j]) + 1).tolist(),
                           "mask": str(mask_file.relative_to(output)), "sha256": digest(mask_file)})
        for i, criterion in enumerate(CONDITIONS, 1):
            episode = pair["episodes"][criterion]
            for method, j in (("cosine", 0), ("clay", i)):
                old = source / "predictions" / method / f"{episode}.png"
                np.testing.assert_array_equal(load_png(old, "L"), masks[:, :, j], err_msg=str(old))

    write_json(output / "frozen_predictions.json", ledger)
    return pairs, cached, predictions, before, thresholds, index, config, metadata["preprocessing"]


def load_annotations(pairs, config):
    episode_file, scene_file = PILOT / "episodes.jsonl", PILOT / "scenes.jsonl"
    require(digest(episode_file) == config["label_manifest_sha256"]["evaluation"], "Pilot episodes changed")
    episodes = {row["episode_id"]: row for row in read_jsonl(episode_file)}
    scenes = {row["scene_id"]: row for row in read_jsonl(scene_file)}
    require(len(episodes) == 300, "Wrong number of pilot episodes")
    annotations = {}
    sources = [episode_file, scene_file]
    for pair in pairs:
        pid = pair["pair_id"]
        ref, target = scenes[pair["reference_scene_id"]], scenes[pair["target_scene_id"]]
        instance_path = PILOT / target["instance_path"]
        reference_path = PILOT / ref["instance_path"]
        sources.extend((instance_path, reference_path))
        data = {"instance_path": instance_path, "reference_path": reference_path, "episodes": {}}
        ref_obj = next(obj for obj in ref["objects"] if obj["object_id"] == pair["reference_object_id"])
        for criterion in CONDITIONS:
            episode = episodes[pair["episodes"][criterion]]
            ids = [obj["object_id"] for obj in target["objects"]]
            positive_ids = [obj["object_id"] for obj in target["objects"] if obj[criterion] == ref_obj[criterion]]
            require(all(episode[k] == pair[k] for k in ("pair_id", "reference_scene_id", "reference_object_id",
                                                         "target_scene_id"))
                    and episode["condition"] == criterion and sorted(ids) == sorted(episode["candidate_object_ids"])
                    and positive_ids and sorted(positive_ids) == sorted(episode["positive_object_ids"]),
                    f"Pilot annotation mismatch for {episode['episode_id']}")
            truth_file = PILOT / episode["ground_truth_mask_path"]
            sources.append(truth_file)
            data["episodes"][criterion] = (positive_ids, truth_file, ids)
        annotations[pid] = data
    return annotations, source_fingerprints(sources)


def classification(label, selected):
    if label < 0:
        return "ambiguous"
    return ("tp" if selected else "fn") if label else ("fp" if selected else "tn")


def evaluate_pair(pair, cached, prediction, annotation, original):
    pid = pair["pair_id"]
    labels, scores = cached
    picks, masks = prediction
    n = len(scores)
    ids = list(range(1, n + 1))
    rankings = [rank_candidates(ids, values.tolist()) for values in scores.T]
    ranks = [{i: r for r, (i, _) in enumerate(ranking, 1)} for ranking in rankings]
    selected = [set(np.flatnonzero(values) + 1) for values in picks.T]

    instances = load_png(annotation["instance_path"], "L")
    ref_instances = load_png(annotation["reference_path"], "L")
    ref_mask = load_png(Path(pair["reference_mask"]), "L") > 0
    np.testing.assert_array_equal(ref_mask, ref_instances == pair["reference_object_id"])
    area, background = cluster_counts(labels, instances == 0, n)
    totals, truths, schemes = {}, {}, {}
    diagnostics, cluster_rows, pixel_rows, switch_rows, pixel_switches = [], [], [], [], []
    pixel_by_condition = {}
    for criterion in CONDITIONS:
        positive_ids, path, candidate_ids = annotation["episodes"][criterion]
        truth = load_png(path, "L") > 0
        np.testing.assert_array_equal(truth, np.isin(instances, positive_ids), err_msg=str(path))
        require(truth.any() and set(np.unique(instances)) == {0, *candidate_ids}, f"Invalid instances for {pid}")
        _, positive = cluster_counts(labels, truth, n)
        totals[criterion], truths[criterion] = positive, truth
        schemes[criterion] = relevance(area, positive)
        origin = original[pair["episodes"][criterion]]
        oracle = float(origin["oracle_iou"])
        for j, bank in enumerate(BANKS):
            for scheme, flags in schemes[criterion].items():
                cluster_rows.append({
                    "pair_id": pid, "episode_id": pair["episodes"][criterion], "criterion": criterion,
                    "conditioning": bank, "scheme": scheme, "majority_exact_ties": int((2 * positive == area).sum()),
                    **cluster_metrics(flags, rankings[j], selected[j]),
                })
            mask = masks[:, :, j]
            tp = int((mask & truth).sum())
            iou, dice = ratio(tp, (mask | truth).sum()), ratio(2 * tp, mask.sum() + truth.sum())
            ap = pixel_ap(scores[:, j], area, positive)
            row = {
                "pair_id": pid, "episode_id": pair["episodes"][criterion], "criterion": criterion,
                "conditioning": bank, "pixel_ap": ap, "iou": iou, "dice": dice, "oracle_iou": oracle,
                "empty_selection": int(not mask.any()), "foreground_prevalence": float(truth.mean()),
            }
            pixel_rows.append(row)
            pixel_by_condition[criterion, bank] = row
    for a, b in SWITCHES:
        location = {"pair_id": pid, "from_criterion": a, "to_criterion": b}
        ai, bi = BANKS.index(a), BANKS.index(b)
        for scheme in SCHEMES:
            for method, (i, j) in zip(METHODS, ((ai, bi), (0, 0))):
                switch_rows.append({
                    **location, "scheme": scheme, "method": method,
                    **switch_metrics(schemes[a][scheme], schemes[b][scheme], picks[:, i], picks[:, j],
                                     scores[:, i], scores[:, j]),
                })
        ga, gb = truths[a], truths[b]
        shared = ga & gb
        for method, (bank_a, bank_b) in zip(METHODS, ((a, b), ("none", "none"))):
            pa, pb = masks[:, :, BANKS.index(bank_a)], masks[:, :, BANKS.index(bank_b)]
            diff_a = pixel_by_condition[a, bank_a]["iou"] - pixel_by_condition[a, bank_b]["iou"]
            diff_b = pixel_by_condition[b, bank_b]["iou"] - pixel_by_condition[b, bank_a]["iou"]
            pixel_switches.append({
                **location, "method": method, **changes(ga, gb, pa, pb),
                "shared_foreground_preservation": ratio((shared & pa & pb).sum(), shared.sum()),
                "iou_preference_a": diff_a, "iou_preference_b": diff_b,
                "directional_iou_contrast": (diff_a + diff_b) / 2,
                "both_iou_preferences_strictly_positive": int(diff_a > 0 and diff_b > 0),
            })
    for offset, cid in enumerate(ids):
        row = {"pair_id": pid, "target_scene_id": pair["target_scene_id"], "cluster_id": cid,
               "area": int(area[offset]), "background_overlap": int(background[offset])}
        for j, bank in enumerate(BANKS):
            row.update({f"score_{bank}": float(scores[offset, j]), f"rank_{bank}": ranks[j][cid],
                        f"selected_{bank}": int(picks[offset, j])})
        for criterion in CONDITIONS:
            positive = totals[criterion][offset]
            row.update({f"intersection_{criterion}": int(positive),
                        f"purity_{criterion}": ratio(positive, area[offset]),
                        f"nonmatching_overlap_{criterion}": int(area[offset] - background[offset] - positive)})
            for scheme in SCHEMES:
                flag = int(schemes[criterion][scheme][offset])
                row[f"relevance_{criterion}_{scheme}"] = flag
                for j, bank in enumerate(BANKS):
                    row[f"class_{criterion}_{bank}_{scheme}"] = classification(flag, picks[offset, j])
        for a, b in SWITCHES:
            for scheme in SCHEMES:
                aa, bb = (schemes[c][scheme][offset] for c in (a, b))
                row[f"expected_{a}_to_{b}_{scheme}"] = (TRANSITIONS[TRANSITION_CODES[2 * aa + bb]]
                                                         if aa >= 0 and bb >= 0 else "excluded")
            sa, sb = (int(picks[offset, BANKS.index(c)]) for c in (a, b))
            row[f"observed_{a}_to_{b}_clay"] = TRANSITIONS[TRANSITION_CODES[2 * sa + sb]]
            row[f"observed_{a}_to_{b}_none"] = "retain" if picks[offset, 0] else "reject"
        diagnostics.append(row)
    return (diagnostics, cluster_rows, switch_rows, pixel_rows, pixel_switches), truths


def run(smoke):
    from evaluation.instruction_switching_report import package_report, summarize, validate, write_report
    from visualization.instruction_switching import render_gallery, render_heatmaps

    output = OUTPUT / "smoke" if smoke else OUTPUT
    pairs, cached, predictions, before, thresholds, index, config, preprocessing = frozen_inputs(output, smoke)
    annotations, label_fingerprints = load_annotations(pairs, config)
    before.update(label_fingerprints)
    old_metrics = {row["episode_id"]: row for row in read_csv(ROOT / "evaluation" / "episode_metrics.csv")}
    filenames = ("cluster_diagnostics.csv", "cluster_episode_metrics.csv", "cluster_switch_metrics.csv",
                 "pixel_episode_metrics.csv", "pixel_switch_metrics.csv")
    tables = {name: [] for name in filenames}
    gallery_inputs = []
    for pair in pairs:
        pid = pair["pair_id"]
        rows, truths = evaluate_pair(pair, cached[pid], predictions[pid], annotations[pid], old_metrics)
        for name, part in zip(filenames, rows, strict=True):
            tables[name].extend(part)
        gallery_inputs.append((pair, cached[pid][0] + 1, predictions[pid][1], truths, rows))
    for name, rows in tables.items():
        write_csv(output / name, rows)

    summary = summarize(output, [p["pair_id"] for p in pairs], tables, smoke)
    summary.update({"mode": "smoke" if smoke else "full", "pairs": len(pairs), "thresholds": thresholds,
                    "cluster_count": len(tables["cluster_diagnostics.csv"]), "crop_preprocessing": preprocessing,
                    "source_fingerprints_sha256": before, "regenerated_artifacts": [],
                    "reconstructed_visual_inputs": "Masked PIL crops using the frozen Step 04 crop function"})
    render_heatmaps(output, summary)
    summary["qualitative"] = render_gallery(output, ROOT / "evaluation", index, gallery_inputs)
    project = ROOT.parents[1]
    after = source_fingerprints(project / relative for relative in before)
    summary["validation"] = validate(output, before == after, len(pairs), old_metrics, summary)
    write_json(output / "summary.json", summary)
    write_report(output, summary)
    require(summary["validation"]["passed"], f"Validation failed. See {output / 'report.md'}")
    package_report(output)
    print(f"Step 05 {'smoke' if smoke else 'full'}: {len(pairs)} pairs, {summary['cluster_count']} clusters")
    print(f"Report: {output / 'report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use the first four frozen evaluation pairs")
    run(parser.parse_args().smoke)
