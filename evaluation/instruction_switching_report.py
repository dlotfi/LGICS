"""Aggregate, audit and report the Step 05 diagnostic tables."""

import json
import os
import tempfile
import zipfile
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score

from data_preparation.prepare_clevr import load_png, read_jsonl
from evaluation.evaluate_conditional_segmentation import PILOT, ROOT, digest, read_csv
from evaluation.evaluate_cosine_baseline import write_csv
from evaluation.evaluate_instruction_switching import (
    BANKS, CONDITIONS, METHODS, SCHEMES, SWITCHES, TRANSITIONS, ratio,
)
from feature_extraction.extract_cluster_clip_features import load_partition

CLUSTER_METRICS = ("ap", "f1", "precision", "recall", "balanced_accuracy", "top1")
PIXEL_METRICS = ("pixel_ap", "iou", "dice")
DIRECTIONS = ("addition", "removal")
REGRESSION_TOLERANCE = 1e-12


def package_report(output):
    """Package the complete report with paths relative to its output directory."""
    files = [
        "report.md", "summary.json", "frozen_predictions.json", "preview.png",
        "cluster_diagnostics.csv", "cluster_episode_metrics.csv", "cluster_conditioning_matrices.csv",
        "cluster_switch_metrics.csv", "cluster_transition_matrices.csv", "pixel_episode_metrics.csv",
        "pixel_conditioning_matrices.csv", "pixel_switch_metrics.csv",
    ]
    paths = [output / name for name in files]
    for directory in ("heatmaps", "qualitative", "predictions"):
        root = output / directory
        if not root.is_dir():
            raise FileNotFoundError(root)
        paths.extend(path for path in root.rglob("*") if path.is_file())
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    target = output / "report.zip"
    with tempfile.NamedTemporaryFile(dir=output, suffix=".zip", delete=False) as temporary:
        temporary_path = temporary.name
    try:
        with zipfile.ZipFile(temporary_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(paths):
                archive.write(path, path.relative_to(output))
        os.replace(temporary_path, target)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return target


def mean(values):
    valid = [value for value in values if value is not None]
    return {"mean": float(np.mean(valid)) if valid else None, "valid": len(valid), "undefined": len(values) - len(valid)}


def means(rows, metrics):
    return {metric: mean([row[metric] for row in rows]) for metric in metrics}


def groups(rows, *keys):
    indexed = defaultdict(list)
    for row in rows:
        indexed[tuple(row[k] for k in keys)].append(row)
    return indexed


def matrix(rows, metrics, restrict_positives):
    out = {}
    keyed = groups(rows, "criterion", "conditioning")
    for criterion in CONDITIONS:
        out[criterion] = {}
        for bank in BANKS:
            group = keyed[criterion, bank]
            valid = [row for row in group if not restrict_positives or row["positive"] > 0]
            entry = means(valid, metrics)
            for metric in metrics:
                entry[metric]["undefined"] += len(group) - len(valid)
            if restrict_positives:
                zero = [row for row in group if not row["positive"]]
                entry.update({
                    "pooled": {key: sum(row[key] for row in group) for key in ("tp", "fp", "fn", "tn")},
                    "empty_selections": sum(row["empty_selection"] for row in group),
                    "empty_eligible_selections": sum(row["empty_eligible_selection"] for row in group),
                    "top_score_tie_episodes": sum(row["top_score_tie"] for row in group),
                    "valid_top_score_tie_episodes": sum(row["top_score_tie"] for row in valid),
                    "top_score_tied_candidates": sum(row["top_score_tied_candidates"] for row in group),
                    "eligible_prevalence": mean([row["prevalence"] for row in group]),
                    "zero_positive": {
                        "episodes": len(zero), "episodes_with_false_selection": sum(row["fp"] > 0 for row in zero),
                        "false_selection_frequency": mean([int(row["fp"] > 0) for row in zero]),
                        "false_selections": sum(row["fp"] for row in zero),
                        "mean_false_selections": mean([row["fp"] for row in zero]),
                    },
                })
            out[criterion][bank] = entry
    return out


class PairBootstrap:
    def __init__(self, pair_ids, enabled):
        self.pair_index = {pair_id: i for i, pair_id in enumerate(pair_ids)}
        self.draws = (np.random.default_rng(42).integers(len(pair_ids), size=(10000, len(pair_ids)))
                      if enabled else None)

    def estimate(self, units):
        # Each unit has a pair key and the numerator and denominator of its contribution.
        totals = np.zeros((len(self.pair_index), 2))
        for pair_id, numerator, denominator in units:
            totals[self.pair_index[pair_id]] += (numerator, denominator)
        if self.draws is None:
            return None
        sums = totals[self.draws].sum(axis=1)
        return np.divide(sums[:, 0], sums[:, 1], out=np.full(len(sums), np.nan), where=sums[:, 1] > 0)

    @staticmethod
    def interval(samples, scale=1):
        if samples is None:
            return None
        valid = samples[np.isfinite(samples)]
        return {"interval": (np.percentile(scale * valid, [2.5, 97.5]).tolist() if len(valid) else None),
                "valid_resamples": len(valid), "undefined_resamples": len(samples) - len(valid)}


def comparison_stats(rows, metrics, bootstrap, bootstrap_metrics, cluster):
    by_episode = groups(rows, "pair_id", "criterion")
    out = {}
    for scope in (*CONDITIONS, "overall"):
        episodes = [{r["conditioning"]: r for r in group} for (_, criterion), group in by_episode.items()
                    if scope in (criterion, "overall")]
        out[scope] = {}
        for metric in metrics:
            units = []
            for episode in episodes:
                criterion = episode["none"]["criterion"]
                correct = episode[criterion]
                if cluster and not correct["positive"]:
                    continue
                wrong_a, wrong_b = (episode[bank][metric] for bank in CONDITIONS if bank != criterion)
                values = (correct[metric], wrong_a, wrong_b, episode["none"][metric])
                if None not in values:
                    units.append((correct["pair_id"], *values))
            correct = [v for _, v, _, _, _ in units]
            wrong = [(a + b) / 2 for _, _, a, b, _ in units]
            none = [v for _, _, _, _, v in units]
            entry = {"correct": mean(correct), "mean_wrong": mean(wrong), "none": mean(none),
                     "valid": len(units), "undefined": len(episodes) - len(units)}
            for comparator, other in (("mean_wrong", wrong), ("none", none)):
                diffs = [a - b for a, b in zip(correct, other, strict=True)]
                stats = mean(diffs)
                entry[f"correct_minus_{comparator}"] = {
                    "mean_pp": 100 * stats["mean"] if stats["mean"] is not None else None,
                    "improvements": sum(v > 0 for v in diffs), "ties": sum(v == 0 for v in diffs),
                    "declines": sum(v < 0 for v in diffs), "valid": len(diffs),
                }
                if metric in bootstrap_metrics:
                    samples = bootstrap.estimate((unit[0], d, 1) for unit, d in zip(units, diffs, strict=True))
                    entry[f"correct_minus_{comparator}"]["paired_95_ci_pp"] = bootstrap.interval(samples, 100)
            comparisons = [
                (v, max(a, b) if cluster else max(a, b, n)) for _, v, a, b, n in units
            ]
            for name, count in (("strict_best", sum(v > best for v, best in comparisons)),
                                ("best_including_ties", sum(v >= best for v, best in comparisons))):
                entry[name] = {"count": count, "rate": ratio(count, len(units)), "valid": len(units)}
            out[scope][metric] = entry
    return out


def prevalence(rows):
    baseline = [row for row in rows if row["conditioning"] == "none"]
    result = {}
    for scope in (*CONDITIONS, "overall"):
        subset = [row for row in baseline if scope in (row["criterion"], "overall")]
        counts = {key: sum(row[key] for row in subset) for key in ("eligible", "excluded", "positive", "negative")}
        result[scope] = {**counts, "pooled_prevalence": ratio(counts["positive"], counts["eligible"]),
                         "mean_episode_prevalence": mean([row["prevalence"] for row in subset]),
                         "zero_positive_episodes": sum(not row["positive"] for row in subset),
                         "episodes": len(subset), "exact_majority_ties": sum(row["majority_exact_ties"] for row in subset)}
    return result


def transition_array(rows):
    return np.array([[sum(row[f"expected_{a}_observed_{b}"] for row in rows)
                      for b in TRANSITIONS] for a in TRANSITIONS])


def transition_summary(rows):
    counts = transition_array(rows)
    support = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    normalized = [[ratio(100 * value, support[i]) for value in row] for i, row in enumerate(counts)]
    classes = {}
    for i, name in enumerate(TRANSITIONS):
        classes[name] = {
            "support": int(support[i]), "predicted": int(predicted[i]),
            "precision": ratio(counts[i, i], predicted[i]),
            "recall": ratio(counts[i, i], support[i]), "f1": ratio(2 * counts[i, i], support[i] + predicted[i]),
        }
    for name, direction in (("select", "addition"), ("deselect", "removal")):
        classes[name].update({
            "mean_per_pair_recall": mean([row[f"{direction}_recall"] for row in rows]),
            "final_state_only_recall": ratio(sum(row[f"{name}_final_state_only"] for row in rows),
                                             classes[name]["support"]),
        })
    return {
        "counts": counts.tolist(), "row_percentages": normalized, "classes": classes,
        "accuracy": ratio(counts.trace(), counts.sum()),
        "macro_f1_supported": mean([entry["f1"] for entry in classes.values() if entry["support"]]),
    }


def direction_summary(rows):
    result = {d: {**means(rows, tuple(f"{d}_{metric}" for metric in ("precision", "recall", "f1"))),
                  **{f"total_{suffix}": sum(row[f"{d}_{suffix}"] for row in rows)
                     for suffix in ("actual", "expected", "tp")}} for d in DIRECTIONS}
    result["mean_change_f1"] = mean([row[f"{d}_f1"] for row in rows for d in DIRECTIONS])
    result["expected_change"] = mean([int(any(row[f"{d}_expected"] for d in DIRECTIONS)) for row in rows])
    return result


def switch_summary(rows, bootstrap, intervals):
    transition = transition_summary(rows)
    reversal = means(rows, ("strict_reversal", "a_correct_preference", "b_correct_preference"))
    reversal.update({key: sum(row[key] for row in rows) for key in ("competing_pairs", "a_score_ties", "b_score_ties")})
    reversal.update({"a_only_empty": sum(not row["a_only"] for row in rows),
                     "b_only_empty": sum(not row["b_only"] for row in rows),
                     "both_empty": sum(not row["a_only"] and not row["b_only"] for row in rows),
                     "either_empty": sum(not row["competing_pairs"] for row in rows)})
    result = {
        "comparisons": len(rows), "eligible": sum(row["eligible"] for row in rows),
        "excluded": sum(row["excluded"] for row in rows), "transition": transition,
        "changes": direction_summary(rows), "rank_reversal": reversal,
        "responsiveness": {**means(rows, ("any_change", "jaccard")), "both_empty": sum(r["both_empty"] for r in rows)},
    }
    samples = {}
    if intervals:
        for metric, numerator, denominator in (
            ("activation_recall", "addition_tp", "addition_expected"),
            ("deactivation_recall", "removal_tp", "removal_expected"),
        ):
            samples[metric] = bootstrap.estimate((row["pair_id"], row[numerator], row[denominator]) for row in rows)
        samples["strict_rank_reversal"] = bootstrap.estimate(
            (row["pair_id"], row["strict_reversal"], 1) for row in rows if row["strict_reversal"] is not None)
        samples["mean_change_f1"] = bootstrap.estimate(
            (row["pair_id"], row[f"{d}_f1"], 1) for row in rows for d in DIRECTIONS if row[f"{d}_f1"] is not None)
        result["paired_95_ci"] = {key: bootstrap.interval(value) for key, value in samples.items()}
    return result, samples


def summarize(output, pair_ids, tables, smoke):
    boot = PairBootstrap(pair_ids, not smoke)
    clusters = groups(tables["cluster_episode_metrics.csv"], "scheme")
    switching = groups(tables["cluster_switch_metrics.csv"], "scheme", "method")
    result = {
        "bootstrap": {"seed": 42, "resamples": 0 if smoke else 10000, "unit": "image pair",
                      "interval": "95% percentile", "paired": True},
        "conventions": {
            "labels": {"majority": "positive >= 1/2, else negative", "two_thirds": "positive >= 2/3, else negative",
                       "high_confidence": "positive >= 2/3, negative <= 1/3, else ambiguous"},
            "cluster_metrics": "Equal episode weighting; AP, top-1, precision, recall and F1 use positive episodes; "
                               "balanced accuracy requires positive and negative clusters. Undefined values are null.",
            "paired_metrics": "Complete cases across four conditions for each metric. Cluster best compares both "
                              "wrong banks; pixel best also includes unconditional cosine.",
            "switching": "Activation and deactivation intervals use pooled recall; transition macro-F1 includes "
                         "classes with nonzero ground-truth support; change F1 weights defined directions equally.",
            "reversal": "Equal weights across valid image/criterion comparisons; ties fail strict preference.",
        },
        "cluster": {}, "switch": {}, "pixel": {},
    }
    matrix_csv, transition_csv, pixel_csv = [], [], []
    for scheme in SCHEMES:
        rows = clusters[(scheme,)]
        data = matrix(rows, CLUSTER_METRICS, True)
        result["cluster"][scheme] = {"matrix": data, "relevance": prevalence(rows),
                                     "comparisons": comparison_stats(rows, CLUSTER_METRICS, boot,
                                                                     ("ap", "f1") if scheme == "majority" else (), True)}
        for criterion in CONDITIONS:
            for bank in BANKS:
                for metric in CLUSTER_METRICS:
                    matrix_csv.append({"scheme": scheme, "criterion": criterion, "conditioning": bank,
                                       "metric": metric, **data[criterion][bank][metric]})

        result["switch"][scheme] = {}
        for a, b in (*SWITCHES, ("overall", "")):
            scope = f"{a}_to_{b}" if b else a
            block = result["switch"][scheme][scope] = {}
            samples = {}
            for method in METHODS:
                chosen = [r for r in switching[scheme, method]
                          if not b or (r["from_criterion"], r["to_criterion"]) == (a, b)]
                block[method], samples[method] = switch_summary(chosen, boot, scheme == "majority")
                trans = block[method]["transition"]
                for i, expected in enumerate(TRANSITIONS):
                    for j, observed in enumerate(TRANSITIONS):
                        transition_csv.append({
                            "scheme": scheme, "comparison": scope, "method": method,
                            "expected": expected, "observed": observed, "count": trans["counts"][i][j],
                            "row_percent": trans["row_percentages"][i][j],
                            "row_support": trans["classes"][expected]["support"],
                        })
            if scheme == "majority" and not smoke:
                block["clay_minus_none_paired_95_ci"] = {
                    key: boot.interval(samples["clay"][key] - samples["none"][key]) for key in samples["clay"]
                }

    rows = tables["pixel_episode_metrics.csv"]
    pixel_data = matrix(rows, PIXEL_METRICS, False)
    result["pixel"] = {"matrix": pixel_data, "comparisons": comparison_stats(rows, PIXEL_METRICS, boot,
                                                                               ("iou", "dice"), False),
                       "switch": {}}
    baseline_pixels = [row for row in rows if row["conditioning"] == "none"]
    result["pixel"]["oracle_iou"] = {
        scope: mean([row["oracle_iou"] for row in baseline_pixels if scope in (row["criterion"], "overall")])
        for scope in (*CONDITIONS, "overall")
    }
    for criterion in CONDITIONS:
        for bank in BANKS:
            for metric in PIXEL_METRICS:
                pixel_csv.append({"criterion": criterion, "conditioning": bank, "metric": metric,
                                  **pixel_data[criterion][bank][metric]})
    for a, b in (*SWITCHES, ("overall", "")):
        scope = f"{a}_to_{b}" if b else a
        block = result["pixel"]["switch"][scope] = {}
        for method in METHODS:
            chosen = [r for r in tables["pixel_switch_metrics.csv"] if r["method"] == method
                      and (not b or (r["from_criterion"], r["to_criterion"]) == (a, b))]
            block[method] = {
                **direction_summary(chosen),
                **means(chosen, ("shared_foreground_preservation", "directional_iou_contrast",
                                 "both_iou_preferences_strictly_positive")),
            }
    write_csv(output / "cluster_conditioning_matrices.csv", matrix_csv)
    write_csv(output / "cluster_transition_matrices.csv", transition_csv)
    write_csv(output / "pixel_conditioning_matrices.csv", pixel_csv)
    return result


def validate(output, sources_unchanged, pairs, original, summary):
    checks = {}
    failures = []

    def check(name, passed, detail=""):
        checks[name] = bool(passed)
        if not passed:
            failures.append(f"{name}: {detail}" if detail else name)

    diagnostics = read_csv(output / "cluster_diagnostics.csv")
    episode = read_csv(output / "cluster_episode_metrics.csv")
    switches = read_csv(output / "cluster_switch_metrics.csv")
    pixels = read_csv(output / "pixel_episode_metrics.csv")
    pixel_switches = read_csv(output / "pixel_switch_metrics.csv")
    matrix_rows = read_csv(output / "cluster_transition_matrices.csv")
    ledger = json.loads((output / "frozen_predictions.json").read_text())
    partitions = json.loads((ROOT / "evaluation/cluster_index.json").read_text())["targets"]
    clusters = groups(diagnostics, "pair_id")
    check("frozen_sources_unchanged", sources_unchanged)
    check("original_study_counts", len(clusters) == pairs and (pairs != 100 or len(diagnostics) == 2793)
          and len(ledger) == pairs * 4 and len(episode) == pairs * 12 * len(SCHEMES)
          and len(switches) == pairs * 3 * len(SCHEMES) * len(METHODS)
          and len(pixels) == pairs * 12 and len(pixel_switches) == pairs * 3 * len(METHODS)
          and len({row["episode_id"] for row in episode}) == pairs * 3
          and len({(r["pair_id"], r["from_criterion"], r["to_criterion"]) for r in switches}) == pairs * 3)

    selections = {}
    saved_masks = {}
    loaded_partitions = {}
    union_ok = True
    for (pid,), rows in clusters.items():
        scene = rows[0]["target_scene_id"]
        partition = load_partition(ROOT / "evaluation", partitions, scene)
        loaded_partitions[pid] = partition
        ids = [int(row["cluster_id"]) for row in rows]
        union_ok &= ids == np.unique(partition).tolist()
        for row in rows:
            area = int(row["area"])
            bg = int(row["background_overlap"])
            for criterion in CONDITIONS:
                overlap, other = (int(row[f"{kind}_{criterion}"]) for kind in ("intersection", "nonmatching_overlap"))
                purity = float(row[f"purity_{criterion}"])
                expected_labels = (int(2 * overlap >= area), int(3 * overlap >= 2 * area),
                                   1 if 3 * overlap >= 2 * area else 0 if 3 * overlap <= area else -1)
                union_ok &= area == (partition == int(row["cluster_id"])).sum()
                union_ok &= bg + overlap + other == area and abs(overlap / area - purity) <= REGRESSION_TOLERANCE
                union_ok &= all(int(row[f"relevance_{criterion}_{s}"]) == v
                                for s, v in zip(SCHEMES, expected_labels, strict=True))
        for bank in BANKS:
            selections[pid, bank] = {int(row["cluster_id"]) for row in rows if int(row[f"selected_{bank}"])}
            ranked = sorted(rows, key=lambda row: (-float(row[f"score_{bank}"]), int(row["cluster_id"])))
            threshold = summary["thresholds"]["cosine" if bank == "none" else "clay"]["threshold"]
            union_ok &= all(int(row[f"rank_{bank}"]) == rank
                            and int(row[f"selected_{bank}"]) == int(float(row[f"score_{bank}"]) >= threshold)
                            for rank, row in enumerate(ranked, 1))
        for record in [r for r in ledger if r["pair_id"] == pid]:
            path = output / record["mask"]
            selected = selections[pid, record["conditioning"]]
            union_ok &= selected == set(record["selected_cluster_ids"]) and digest(path) == record["sha256"]
            mask = load_png(path, "L")
            union_ok &= np.array_equal(mask, np.isin(partition, list(selected)))
            saved_masks[pid, record["conditioning"]] = mask.astype(bool)
    check("exported_masks_are_exact_partition_unions", union_ok and len(selections) == len(ledger))

    episode_stats = {}
    episode_ok = True
    for row in episode:
        pid, criterion, scheme, bank = (row[k] for k in ("pair_id", "criterion", "scheme", "conditioning"))
        eligible = {int(r["cluster_id"]): (int(r[f"relevance_{criterion}_{scheme}"]), float(r[f"score_{bank}"]))
                    for r in clusters[pid,] if int(r[f"relevance_{criterion}_{scheme}"]) >= 0}
        pos = {cid for cid, (flag, _) in eligible.items() if flag}
        neg = set(eligible) - pos
        selected = selections[pid, bank]
        tp, fp, fn, tn = map(len, (selected & pos, selected & neg, pos - selected, neg - selected))
        ap = average_precision_score([flag for flag, _ in eligible.values()],
                                     [score for _, score in eligible.values()]) if pos else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        episode_ok &= all(int(row[key]) == val for key, val in {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "eligible": len(eligible), "positive": len(pos),
            "excluded": len(clusters[pid,]) - len(eligible),
        }.items())
        episode_ok &= ((not row["ap"] if ap is None else abs(float(row["ap"]) - ap) <= REGRESSION_TOLERANCE)
                       and (not row["f1"] if f1 is None else abs(float(row["f1"]) - f1) <= REGRESSION_TOLERANCE))
        episode_stats.setdefault((scheme, criterion, bank), []).append((ap, f1 if pos else None))
    for (scheme, criterion, bank), values in episode_stats.items():
        data = summary["cluster"][scheme]["matrix"][criterion][bank]
        for metric, column in zip(("ap", "f1"), zip(*values, strict=True), strict=True):
            independent = mean(column)
            cell = data[metric]
            episode_ok &= cell["valid"] == independent["valid"] and cell["undefined"] == independent["undefined"]
            episode_ok &= (cell["mean"] is None if independent["mean"] is None
                           else abs(cell["mean"] - independent["mean"]) <= REGRESSION_TOLERANCE)
    check("independent_cluster_ap_f1_and_denominators", episode_ok)

    combined = defaultdict(int)
    eligible_counts = defaultdict(int)
    switch_ok = True
    baseline_ok = True
    for row in switches:
        pid, a, b, scheme, method = (row[k] for k in
                                      ("pair_id", "from_criterion", "to_criterion", "scheme", "method"))
        r_a, r_b, jointly_eligible = set(), set(), set()
        observed = defaultdict(int)
        score_rows = {int(r["cluster_id"]): r for r in clusters[pid,]}
        sa, sb = (selections[pid, a], selections[pid, b]) if method == "clay" else (selections[pid, "none"],) * 2
        names = {(1, 0): "deselect", (0, 1): "select", (1, 1): "retain", (0, 0): "reject"}
        for cid, cluster in score_rows.items():
            va, vb = (int(cluster[f"relevance_{criterion}_{scheme}"]) for criterion in (a, b))
            if min(va, vb) < 0:
                switch_ok &= cluster[f"expected_{a}_to_{b}_{scheme}"] == "excluded"
                continue
            jointly_eligible.add(cid)
            if va:
                r_a.add(cid)
            if vb:
                r_b.add(cid)
            expected = names[va, vb]
            actual = names[cid in sa, cid in sb]
            observed[expected, actual] += 1
            switch_ok &= (cluster[f"expected_{a}_to_{b}_{scheme}"] == expected
                          and cluster[f"observed_{a}_to_{b}_{method}"] == actual)
        switch_ok &= int(row["eligible"]) == len(jointly_eligible)
        switch_ok &= int(row["excluded"]) == len(score_rows) - len(jointly_eligible)
        eligible_counts[scheme, method] += len(jointly_eligible)
        for expected in TRANSITIONS:
            for actual in TRANSITIONS:
                count = observed[expected, actual]
                switch_ok &= int(row[f"expected_{expected}_observed_{actual}"]) == count
                for scope in ("overall", f"{a}_to_{b}"):
                    combined[scheme, method, scope, expected, actual] += count
        for direction, expected, actual in (
            ("addition", r_b - r_a, (sb - sa) & jointly_eligible),
            ("removal", r_a - r_b, (sa - sb) & jointly_eligible),
        ):
            switch_ok &= tuple(int(row[f"{direction}_{k}"]) for k in ("expected", "actual", "tp")) == (
                len(expected), len(actual), len(expected & actual))
        left_key, right_key = (a, b) if method == "clay" else ("none", "none")
        candidates = [(i, j) for i in r_a - r_b for j in r_b - r_a]
        prefs = [(
            float(score_rows[i][f"score_{left_key}"]) - float(score_rows[j][f"score_{left_key}"]),
            float(score_rows[j][f"score_{right_key}"]) - float(score_rows[i][f"score_{right_key}"]),
        ) for i, j in candidates]
        switch_ok &= int(row["competing_pairs"]) == len(prefs)
        for metric, numerator in (
            ("a_correct_preference", sum(x > 0 for x, _ in prefs)),
            ("b_correct_preference", sum(y > 0 for _, y in prefs)),
            ("strict_reversal", sum(x > 0 and y > 0 for x, y in prefs)),
        ):
            switch_ok &= (float(row[metric]) == numerator / len(prefs) if prefs else not row[metric])
        switch_ok &= int(row["a_score_ties"]) == sum(x == 0 for x, _ in prefs)
        switch_ok &= int(row["b_score_ties"]) == sum(y == 0 for _, y in prefs)
        if method == "none":
            baseline_ok &= (int(row["any_change"]) == 0 and float(row["jaccard"]) == 1
                            and (not row["strict_reversal"] or float(row["strict_reversal"]) == 0)
                            and all(not row[f"{d}_recall"] or float(row[f"{d}_recall"]) == 0 for d in DIRECTIONS))
    sums = groups(matrix_rows, "scheme", "method", "comparison", "expected")
    matrix_ok = len(matrix_rows) == len(SCHEMES) * len(METHODS) * 4 * 16
    for key, rows in sums.items():
        support = sum(combined[(*key, observed)] for observed in TRANSITIONS)
        matrix_ok &= len(rows) == 4 and len({row["observed"] for row in rows}) == 4
        for row in rows:
            count = combined[(*key, row["observed"])]
            matrix_ok &= int(row["count"]) == count and int(row["row_support"]) == support
            matrix_ok &= (abs(float(row["row_percent"]) - 100 * count / support) <= REGRESSION_TOLERANCE
                          if support else not row["row_percent"])
    for scheme in SCHEMES:
        for method in METHODS:
            coverage = summary["switch"][scheme]["overall"][method]
            eligible = eligible_counts[scheme, method]
            matrix_ok &= coverage["eligible"] == eligible and coverage["excluded"] == 3 * len(diagnostics) - eligible
            matrix_ok &= scheme == "high_confidence" or eligible == 3 * len(diagnostics)
            matrix_ok &= sum(map(sum, coverage["transition"]["counts"])) == eligible
    check("independent_transition_change_and_reversal_counts", switch_ok)
    check("pooled_matrix_totals_and_row_normalization", matrix_ok)
    check("unconditional_selection_and_ranking_invariance", baseline_ok)

    worst = 0.0
    annotation_files = {r["episode_id"]: PILOT / r["ground_truth_mask_path"]
                        for r in read_jsonl(PILOT / "episodes.jsonl")}
    ground_truth = {episode_id: load_png(annotation_files[episode_id], "L") > 0
                    for episode_id in {row["episode_id"] for row in pixels}}
    independent_pixel_ok = True
    for row in pixels:
        old = original[row["episode_id"]]
        criterion, bank = row["criterion"], row["conditioning"]
        pred, truth = saved_masks[row["pair_id"], bank], ground_truth[row["episode_id"]]
        tp = np.count_nonzero(pred & truth)
        iou = tp / np.count_nonzero(pred | truth)
        dice = 2 * tp / (np.count_nonzero(pred) + np.count_nonzero(truth))
        independent_pixel_ok &= (abs(float(row["iou"]) - iou) <= REGRESSION_TOLERANCE
                                 and abs(float(row["dice"]) - dice) <= REGRESSION_TOLERANCE)
        ap = old["cosine_pixel_ap"] if bank == "none" else old[f"clay_ap_using_{bank}"]
        errors = [abs(float(row["pixel_ap"]) - float(ap))]
        if bank in ("none", criterion):
            key = "cosine" if bank == "none" else "clay"
            errors.extend(abs(float(row[m]) - float(old[f"{key}_{m}"])) for m in ("iou", "dice"))
        errors.append(abs(float(row["oracle_iou"]) - float(old["oracle_iou"])))
        errors.append(max(0.0, float(row["iou"]) - float(row["oracle_iou"])))
        worst = max(worst, *errors)
    check("saved_step04_pixel_regressions_and_oracle", worst <= REGRESSION_TOLERANCE,
          f"maximum absolute discrepancy {worst:.12g}")
    check("independent_cross_condition_pixel_overlap", independent_pixel_ok)
    if pairs == 100:
        published_ap = [[20.90, 36.74, 24.16, 31.09], [29.99, 39.54, 73.00, 59.83], [17.77, 31.88, 36.93, 47.95]]
        published_iou_dice = [(8.49, 20.95, 11.98, 30.09), (12.00, 48.16, 16.19, 59.25), (4.94, 31.51, 7.42, 43.76)]
        pm = summary["pixel"]["matrix"]
        rounding_ok = all(round(100 * pm[c][b]["pixel_ap"]["mean"], 2) == published_ap[i][j]
                          for i, c in enumerate(CONDITIONS) for j, b in enumerate(BANKS))
        for c, expected in zip(CONDITIONS, published_iou_dice, strict=True):
            rounding_ok &= tuple(round(100 * pm[c][b][m]["mean"], 2)
                                 for m in ("iou", "dice") for b in ("none", c)) == expected
        pc = summary["pixel"]["comparisons"]["overall"]
        rounding_ok &= tuple(round(100 * pc[m][b]["mean"], 2) for m in PIXEL_METRICS for b in ("none", "correct")) == (
            22.89, 52.56, 8.48, 33.54, 11.86, 44.37)
        rounding_ok &= round(100 * pc["pixel_ap"]["mean_wrong"]["mean"], 2) == 37.24
        check("published_pixel_rounding", rounding_ok)

    pixel_by_key = {(r["pair_id"], r["criterion"], r["conditioning"]): r for r in pixels}
    pixel_switch_ok = True
    for row in pixel_switches:
        pid, a, b = (row[k] for k in ("pair_id", "from_criterion", "to_criterion"))
        u, v = (a, b) if row["method"] == "clay" else ("none", "none")
        iou_a = float(pixel_by_key[pid, a, u]["iou"]) - float(pixel_by_key[pid, a, v]["iou"])
        iou_b = float(pixel_by_key[pid, b, v]["iou"]) - float(pixel_by_key[pid, b, u]["iou"])
        pixel_switch_ok &= (float(row["directional_iou_contrast"]) == (iou_a + iou_b) / 2
                            and int(row["both_iou_preferences_strictly_positive"]) == int(iou_a > 0 and iou_b > 0))
    check("directional_pixel_iou_uses_both_own_truth_preferences", pixel_switch_ok)

    gallery = output / "qualitative"
    crop_index = read_csv(gallery / "crop_index.csv")
    crop_keys = {(r["pair_id"], r["target_scene_id"], r["cluster_id"]) for r in crop_index}
    cluster_keys = {(r["pair_id"], r["target_scene_id"], r["cluster_id"]) for r in diagnostics}
    index_html = (gallery / "index.html").read_text()
    gallery_ok = len(crop_index) == len(crop_keys) == len(diagnostics) and crop_keys == cluster_keys
    for (pid,), local in clusters.items():
        files = ("partition.png", "crops.png", "predictions.png", "color.png", "shape.png", "material.png", "index.html")
        gallery_ok &= all(f'href="{pid}/{name}"' in index_html and (gallery / pid / name).is_file() for name in files)
        gallery_ok &= read_csv(gallery / pid / "clusters.csv") == local
        displayed = [r for r in crop_index if r["pair_id"] == pid]
        gallery_ok &= [int(r["sheet_position"]) for r in displayed] == list(range(2, len(local) + 2))
        gallery_ok &= all(int(r["crop_width"]) == int(r["crop_height"]) > 0
                          and (gallery / r["crop_sheet"]).is_file() for r in displayed)
        gallery_ok &= all(loaded_partitions[pid][int(r["label_y"]), int(r["label_x"])] == int(r["cluster_id"])
                          for r in displayed)
    check("all_gallery_pairs_crops_and_cluster_ids", gallery_ok)
    return {"passed": not failures, "checks": checks, "failures": failures,
            "max_absolute_step04_pixel_error": worst,
            "counts": {"predictions": len(ledger), "cluster_records": len(diagnostics),
                       "original_episodes": pairs * 3, "labels_before_exclusions": len(diagnostics) * 3,
                       "cluster_episode_rows": len(episode), "pixel_episode_rows": len(pixels),
                       "criterion_pair_comparisons": pairs * 3, "cluster_switch_rows": len(switches),
                       "pixel_switch_rows": len(pixel_switches), "gallery_crops": len(crop_index)}}


def pct(value):
    return "Undefined" if value is None else f"{100 * value:.2f}%"


def pp(value):
    return "Undefined" if value is None else f"{value:+.2f} pp"


def interval(data, percent=True):
    if data is None or data["interval"] is None:
        return "Undefined"
    low, high = data["interval"]
    bounds = f"{pct(low)} to {pct(high)}" if percent else f"{pp(low)} to {pp(high)}"
    return f"{bounds} ({data['undefined_resamples']} undefined)"


def markdown_table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value) for value in values) + " |"
    return "\n".join((line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)))


def conditioning_table(matrix_data, metric):
    return markdown_table(("Intended criterion", *[b.title() for b in BANKS]), [
        (c.title(), *[f"{pct(matrix_data[c][b][metric]['mean'])} ({matrix_data[c][b][metric]['valid']})"
                      for b in BANKS]) for c in CONDITIONS
    ])


def comparison_table(data, metrics, show_intervals):
    rows = []
    for criterion, result in data.items():
        for metric in metrics:
            x = result[metric]
            wrong, none = (x[f"correct_minus_{target}"] for target in ("mean_wrong", "none"))
            increases = lambda item: f"{item['improvements']}/{item['ties']}/{item['declines']}"
            entry = [criterion.title(), metric.replace("_", " ").upper(),
                     *(pct(x[k]["mean"]) for k in ("correct", "mean_wrong", "none")),
                     pp(wrong["mean_pp"]), pp(none["mean_pp"]), increases(wrong), increases(none),
                     *(f"{pct(x[k]['rate'])} ({x[k]['count']}/{x[k]['valid']})"
                       for k in ("strict_best", "best_including_ties"))]
            if show_intervals:
                entry.extend(interval(item.get("paired_95_ci_pp"), percent=False) for item in (wrong, none))
            rows.append(entry)
    headers = ("Criterion", "Metric", "Correct", "Mean wrong", "Cosine", "Gain vs wrong", "Gain vs cosine",
               "W/T/L vs wrong", "W/T/L vs cosine", "Strict best", "Best incl. ties")
    if show_intervals:
        headers += ("95% CI vs wrong", "95% CI vs cosine")
    return markdown_table(headers, rows)


def interpretation(cluster, switching):
    ap, f1 = (cluster["overall"][m] for m in ("ap", "f1"))
    statements = []
    for entry, name in ((ap, "Cluster AP"), (f1, "Cluster F1")):
        changes = [entry[f"correct_minus_{key}"]["mean_pp"] for key in ("mean_wrong", "none")]
        if all(value is not None and value > 0 for value in changes):
            statements.append(f"{name} was higher with correct conditioning than with either comparison average.")
        else:
            statements.append(f"{name} gains were {pp(changes[0])} against mean wrong and {pp(changes[1])} against cosine.")
    clay = switching["overall"]["clay"]
    strict = clay["rank_reversal"]["strict_reversal"]["mean"]
    activation = clay["transition"]["classes"]["select"]["recall"]
    deactivation = clay["transition"]["classes"]["deselect"]["recall"]
    if strict is not None and activation is not None and deactivation is not None:
        statements.append(f"CLAY reversed {pct(strict)} of competing rankings on average and correctly executed "
                          f"{pct(activation)} of expected activations and {pct(deactivation)} of expected deactivations.")
    return " ".join(statements)


def write_report(output, summary):
    full = summary["mode"] == "full"
    cluster = summary["cluster"]["majority"]
    switch = summary["switch"]["majority"]
    pix = summary["pixel"]
    validation = summary["validation"]
    evaluator = "CUDA_VISIBLE_DEVICES='' conda run -n lgics --no-capture-output python -B -m evaluation.evaluate_instruction_switching"
    commands = validation.get("executed_commands", [evaluator if full else f"{evaluator} --smoke"])
    values = [
        "# Step 05 — Instruction switching on frozen CLEVR clusters",
        f"Evaluated {summary['pairs']} original image pairs, {validation['counts']['original_episodes']} episodes, "
        f"and {summary['cluster_count']:,} clusters with cosine 0.88 and CLAY 0.32.",
        interpretation(cluster["comparisons"], switch),
        "## Cluster ranking and selection",
        "Cells show percent and valid episodes. Cluster AP groups exact score ties. Top-1 breaks score ties by original "
        "numeric ID. The main AP, F1, precision and recall summaries use episodes with an eligible positive. "
        "Empty eligible selections contribute zero recall and F1 in those episodes. Their precision is undefined. "
        "Balanced accuracy also requires an eligible negative.",
        "### Majority cluster AP", conditioning_table(cluster["matrix"], "ap"),
        "### Majority cluster F1", conditioning_table(cluster["matrix"], "f1"),
        "### Correct conditioning comparisons",
        "W/T/L counts compare correct conditioning with the named comparator on the same episode. "
        "Strict best and best including ties compare against both wrong instruction banks.",
        comparison_table(cluster["comparisons"], ("ap", "f1"), full),
        "### False selections in episodes with no eligible positives",
        "Frequency and mean use every zero-positive episode in the row, including those without a selection.",
    ]
    false_rows = []
    for scheme in SCHEMES:
        for criterion in (*CONDITIONS, "overall"):
            for bank in BANKS:
                if criterion == "overall":
                    parts = [summary["cluster"][scheme]["matrix"][c][bank]["zero_positive"] for c in CONDITIONS]
                    episodes = sum(x["episodes"] for x in parts)
                    with_fp = sum(x["episodes_with_false_selection"] for x in parts)
                    total = sum(x["false_selections"] for x in parts)
                else:
                    x = summary["cluster"][scheme]["matrix"][criterion][bank]["zero_positive"]
                    episodes, with_fp, total = x["episodes"], x["episodes_with_false_selection"], x["false_selections"]
                false_rows.append((scheme, criterion.title(), bank.title(), episodes, with_fp,
                                   pct(ratio(with_fp, episodes)), total, f"{total/episodes:.2f}" if episodes else "Undefined"))
    values += [markdown_table(("Relevance", "Criterion", "Bank", "Zero-positive episodes", "With false selections",
                               "Frequency", "False selections", "Mean false selections"), false_rows),
               "## Directional cluster switching",
               "Activation and deactivation require the initial and final selection states to match the expected states. "
               "The two directional recalls below use pooled expected transitions. Transition macro-F1 weights "
               "classes with nonzero ground-truth support equally. The unchanged cosine selection can only retain or reject."]

    transitions = []
    for scope, methods in switch.items():
        for method in METHODS:
            result = methods[method]
            t = result["transition"]
            states = [t["classes"][state] for state in ("select", "deselect", "retain", "reject")]
            transitions.append([scope.replace("_to_", " → "), method,
                                *[f"{pct(x['recall'])} ({x['support']})" for x in states],
                                pct(t["macro_f1_supported"]["mean"]), pct(t["accuracy"]),
                                pct(result["changes"]["mean_change_f1"]["mean"])])
    values += [markdown_table(("Comparison", "Method", "Activate", "Deactivate", "Retain", "Reject", "Macro-F1",
                               "Accuracy", "Change F1"), transitions)]
    for method in METHODS:
        selected = switch["overall"][method]
        trans = selected["transition"]
        values += [f"### {method.upper()} pooled transition counts and row percentages",
                   markdown_table(("Expected / observed", *[t.title() for t in TRANSITIONS]), [
                       (name.title(), *[f"{count:,} ({pct(percent/100) if percent is not None else 'Undefined'})"
                                         for count, percent in zip(counts, percentages, strict=True)])
                       for name, counts, percentages in zip(TRANSITIONS, trans["counts"], trans["row_percentages"], strict=True)
                   ])]
    transitions_detail = []
    for method in METHODS:
        trans = switch["overall"][method]["transition"]["classes"]
        for label in ("select", "deselect"):
            x = trans[label]
            transitions_detail.append((method, label, pct(x["precision"]), pct(x["f1"]),
                                       f"{pct(x['mean_per_pair_recall']['mean'])} ({x['mean_per_pair_recall']['valid']})",
                                       pct(x["final_state_only_recall"])))
    values += [markdown_table(("Method", "Transition", "Precision", "F1", "Mean per-pair recall (n)",
                               "Correct final state alone"), transitions_detail),
               "### Strict rank reversal",
               "Each preference compares competing clusters within a single bank. The strict reversal rate is an "
               "equal-weight mean over valid image/criterion comparisons. Tied scores fail the strict test."]
    reverse_rows = []
    for scope, methods in switch.items():
        for method in METHODS:
            r = methods[method]["rank_reversal"]
            reverse_rows.append((scope.replace("_to_", " → "), method,
                                 *(pct(r[k]["mean"]) for k in ("a_correct_preference", "b_correct_preference", "strict_reversal")),
                                 r["a_score_ties"], r["b_score_ties"], r["competing_pairs"], r["strict_reversal"]["valid"],
                                 r["a_only_empty"], r["b_only_empty"], r["both_empty"]))
    values += [markdown_table(("Comparison", "Method", "A preference", "B preference", "Strict reversal", "A ties",
                               "B ties", "Competing cluster pairs", "Valid image comparisons", "A-only empty",
                               "B-only empty", "Both empty"), reverse_rows)]
    if full:
        values += ["### Paired 95% bootstrap intervals",
                   "Each of the 10,000 resamples draws whole image pairs using seed 42. Every draw retains the pair’s "
                   "criteria and switching comparisons. Intervals use the original metric weighting. Parentheses give "
                   "the number of undefined bootstrap draws."]
        ci_rows = []
        for scope, methods in switch.items():
            for method in METHODS:
                ci = methods[method]["paired_95_ci"]
                ci_rows.append((scope.replace("_to_", " → "), method,
                                *(interval(ci[k]) for k in ("strict_rank_reversal", "activation_recall",
                                                           "deactivation_recall", "mean_change_f1"))))
        values += [markdown_table(("Comparison", "Method", "Strict reversal", "Activation recall", "Deactivation recall",
                                   "Change F1"), ci_rows)]
    switching_detail = []
    for method in METHODS:
        x = switch["overall"][method]
        for direction in DIRECTIONS:
            entry = x["changes"][direction]
            switching_detail.append((method, direction,
                                     *[f"{pct(entry[f'{direction}_{m}']['mean'])} ({entry[f'{direction}_{m}']['valid']})"
                                       for m in ("precision", "recall", "f1")],
                                     pct(x["changes"]["expected_change"]["mean"]),
                                     pct(x["responsiveness"]["any_change"]["mean"]),
                                     pct(x["responsiveness"]["jaccard"]["mean"]), x["responsiveness"]["both_empty"]))
    values += ["### Changes in the selected-ID sets",
               markdown_table(("Method", "Direction", "Precision (n)", "Recall (n)", "F1 (n)", "Any expected change",
                               "Any actual change", "Mean Jaccard", "Both selections empty"), switching_detail),
               "## Sensitivity to purity definitions"]
    sensitivity = []
    for scheme in SCHEMES:
        c = summary["cluster"][scheme]
        r = c["relevance"]["overall"]
        comp = c["comparisons"]["overall"]
        s = summary["switch"][scheme]["overall"]["clay"]
        sensitivity.append((scheme, r["positive"], r["negative"], r["excluded"], pct(r["pooled_prevalence"]),
                            r["exact_majority_ties"], r["zero_positive_episodes"], s["eligible"], s["excluded"],
                            pp(comp["ap"]["correct_minus_mean_wrong"]["mean_pp"]),
                            pp(comp["ap"]["correct_minus_none"]["mean_pp"]),
                            pp(comp["f1"]["correct_minus_mean_wrong"]["mean_pp"]),
                            pp(comp["f1"]["correct_minus_none"]["mean_pp"]),
                            pct(s["rank_reversal"]["strict_reversal"]["mean"]),
                            pct(s["transition"]["classes"]["select"]["recall"]),
                            pct(s["transition"]["classes"]["deselect"]["recall"]),
                            pct(s["changes"]["mean_change_f1"]["mean"])))
    values += [markdown_table(("Scheme", "Positive", "Negative", "Ambiguous", "Prevalence", "Exact 1/2 ties",
                               "Zero-positive episodes", "Joint eligible", "Joint excluded", "AP gain vs wrong",
                               "AP gain vs cosine", "F1 gain vs wrong", "F1 gain vs cosine", "Reversal", "Activate",
                               "Deactivate", "Change F1"), sensitivity),
               "Majority labels include exact halves. Two-thirds labels include exact two-thirds. High-confidence "
               "labels count exact thirds as negative and exact two-thirds as positive. Intermediate labels are "
               "excluded only from cluster evaluation. Scheme coverage differs as a result.",
               "## Supporting pixel metrics"]
    for metric, label in zip(PIXEL_METRICS, ("Pixel AP", "Foreground IoU", "Dice"), strict=True):
        values += [f"### {label}", conditioning_table(pix["matrix"], metric)]
    values += ["### Pixel conditioning comparisons",
               "Pixel best counts compare the correct bank against both other banks and cosine.",
               comparison_table(pix["comparisons"], PIXEL_METRICS, full),
               f"The saved best-union oracle mean IoU was {pct(pix['oracle_iou']['overall']['mean'])}."]
    pixel_rows = []
    for scope, methods in pix["switch"].items():
        for method, row in methods.items():
            pixel_rows.append((scope.replace("_to_", " → "), method,
                               pct(row["addition"]["addition_f1"]["mean"]), pct(row["removal"]["removal_f1"]["mean"]),
                               pct(row["shared_foreground_preservation"]["mean"]),
                               pp(100 * row["directional_iou_contrast"]["mean"]),
                               pct(row["both_iou_preferences_strictly_positive"]["mean"]),
                               row["both_iou_preferences_strictly_positive"]["valid"]))
    values += ["### Directional pixel diagnostics",
               markdown_table(("Comparison", "Method", "Addition F1", "Removal F1", "Shared foreground preserved",
                               "Mean directional IoU contrast", "Both own-truth IoUs strictly better", "Comparisons"),
                              pixel_rows),
               "## Qualitative examples",
               "[Compact preview](preview.png) · [Full diagnostic gallery](qualitative/index.html)"]
    for role, pid in summary["qualitative"]["examples"].items():
        values.append(f"- {role.replace('_', ' ').title()} [{pid}](qualitative/{pid}/index.html), "
                      f"mean cluster change F1 {pct(summary['qualitative']['pair_metrics'][pid]['change_f1'])}.")
    undefined = summary["qualitative"]["undefined_pair_change_f1"]
    values.append(f"Pair selection omitted {undefined} undefined change F1 means from the median and minimum. "
                  "These retrospective examples illustrate how the scores, labels and selections interact.")
    for role, case in summary["qualitative"]["verified_switch_examples"].items():
        if case is None:
            values.append(f"No {role} example was available among these pairs.")
        else:
            a, b = case["from"], case["to"]
            purity_a, purity_b = map(pct, case["purities"])
            before_rank, after_rank = case["ranks"]
            before_selected, after_selected = ("selected" if x else "unselected" for x in case["selected"])
            title = "Correct switch" if role == "correct" else "Switching failure"
            values.append(f"**{title}.** {case['pair_id']} cluster {case['cluster_id']} under {a} → {b} had purities "
                          f"{purity_a} and {purity_b} and ranks {before_rank} and {after_rank}. The expected transition "
                          f"was {case['expected']}. Its selection went from {before_selected} to {after_selected} "
                          f"({case['observed']}).")
    inspection = summary["qualitative"].get("visual_inspection")
    if inspection:
        values.append(inspection["note"])
    values += ["## Interpretation",
               "The ranking, thresholded selection, and switching results answer different questions. Ranking can "
               "improve while scores on both sides of a comparison stay on the same side of the frozen threshold. "
               "Each cluster receives equal weight despite substantial size differences. Fragmentation, mixed objects "
               "and background inside a region limit what the fixed partition and purity labels can describe. "
               "Purity labels assess predominant relevance. The best-union oracle optimizes pixel IoU for the same "
               "partition. The evidence comes from predefined banks and a retrospective synthetic CLEVR pilot.",
               "## Validation and artifacts",
               f"Validation {'passed' if validation['passed'] else 'failed'}. The largest absolute deviation from "
               f"saved Step 04 pixel metrics was {validation['max_absolute_step04_pixel_error']:.3g}. "
               f"Verified {validation['counts']['predictions']} partition-union predictions, "
               f"{validation['counts']['labels_before_exclusions']:,} cluster/criterion labels, and "
               f"{validation['counts']['gallery_crops']:,} candidate crops.",
               " ".join(validation["failures"]) if validation["failures"] else "",
               "```bash\n" + "\n".join(commands) + "\n```",
               "[Summary and source fingerprints](summary.json) · [Frozen predictions](frozen_predictions.json) · "
               "[Cluster records](cluster_diagnostics.csv) · [Cluster episode metrics](cluster_episode_metrics.csv) · "
               "[Cluster matrices](cluster_conditioning_matrices.csv) · [Cluster switches](cluster_switch_metrics.csv) · "
               "[Transition matrices](cluster_transition_matrices.csv) · [Pixel episodes](pixel_episode_metrics.csv) · "
               "[Pixel matrices](pixel_conditioning_matrices.csv) · [Pixel switches](pixel_switch_metrics.csv) · "
               "[Heatmaps](heatmaps/)"]
    (output / "report.md").write_text("\n\n".join(part for part in values if part) + "\n", encoding="utf-8")
