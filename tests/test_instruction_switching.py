import unittest

import numpy as np

from evaluation.evaluate_instruction_switching import changes, cluster_metrics, relevance, reversals, switch_metrics
from evaluation.instruction_switching_report import PairBootstrap, comparison_stats, matrix


class RelevanceTests(unittest.TestCase):
    def test_exact_boundaries_and_mixed_clusters(self):
        positive = np.array([0, 1, 2, 3, 4, 5, 6])
        labels = relevance(np.full(7, 6), positive)
        self.assertEqual(labels["majority"].tolist(), [0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(labels["two_thirds"].tolist(), [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(labels["high_confidence"].tolist(), [0, 0, 0, -1, 1, 1, 1])

    def test_ap_groups_ties_and_top1_breaks_by_id(self):
        row = cluster_metrics(np.array([0, 1, 0, 1]), [(1, 0.9), (2, 0.8), (3, 0.8), (4, 0.7)], {2})
        self.assertAlmostEqual(row["ap"], 5 / 12)
        top = cluster_metrics(np.array([0, 1]), [(1, 0.5), (2, 0.5)], set())
        self.assertEqual(top["ap"], 0.5)
        self.assertEqual(top["top1"], 0)
        self.assertEqual(top["top_score_tie"], 1)
        self.assertEqual(top["top_score_tied_candidates"], 2)

    def test_empty_eligible_selection_and_zero_positives(self):
        ranking = [(2, 0.9), (1, 0.8), (3, 0.3)]
        row = cluster_metrics(np.array([1, -1, 0]), ranking, {2})
        self.assertEqual((row["eligible"], row["excluded"], row["ap"], row["top1"]), (2, 1, 1, 1))
        self.assertEqual((row["precision"], row["recall"], row["f1"]), (None, 0, 0))
        self.assertEqual((row["empty_selection"], row["empty_eligible_selection"]), (0, 1))
        zero = cluster_metrics(np.array([0, -1, 0]), ranking, {1, 2})
        self.assertEqual((zero["ap"], zero["recall"], zero["f1"], zero["fp"]), (None, None, 0, 1))
        absent = cluster_metrics(np.array([0, -1, 0]), ranking, set())
        rows = [dict(criterion="color", conditioning="none", **r) for r in (zero, absent)]
        info = matrix(rows, ("ap", "f1", "precision"), True)["color"]["none"]
        self.assertEqual(info["f1"]["valid"], 0)
        self.assertEqual(info["f1"]["undefined"], 2)
        self.assertEqual(info["zero_positive"]["false_selection_frequency"]["mean"], 0.5)
        self.assertEqual(info["zero_positive"]["mean_false_selections"]["mean"], 0.5)

    def test_best_bank_is_compared_to_both_wrong_banks(self):
        rows = []
        for pair_id, scores in (("a", (0.25, 0.75, 1, 0)), ("b", (0.25, 1, 1, 0))):
            for bank, score in zip(("none", "color", "shape", "material"), scores, strict=True):
                rows.append(dict(pair_id=pair_id, criterion="color", conditioning=bank, positive=1, ap=score))
        comparison = comparison_stats(rows, ("ap",), PairBootstrap(["a", "b"], False), (), True)["overall"]["ap"]
        self.assertEqual(comparison["correct_minus_mean_wrong"]["improvements"], 2)
        self.assertEqual(comparison["strict_best"]["count"], 0)
        self.assertEqual(comparison["best_including_ties"]["count"], 1)


class SwitchingTests(unittest.TestCase):
    def setUp(self):
        self.a = np.array([1, 0, 1, 0, -1, 1])
        self.b = np.array([0, 1, 1, 0, 1, -1])
        self.sa = self.a == 1
        self.sb = self.b == 1
        self.score_a = np.array([0.6, 0.2, 0.7, 0.1, 0.7, 0.8])
        self.score_b = np.array([0.3, 0.9, 0.8, 0.2, 0.2, 0.8])

    def evaluate(self, sa, sb):
        return switch_metrics(self.a, self.b, sa, sb, self.score_a, self.score_b)

    def test_perfect_switch_and_ambiguous_pairs(self):
        row = self.evaluate(self.sa, self.sb)
        self.assertEqual((row["eligible"], row["excluded"]), (4, 2))
        for category in ("select", "deselect", "retain", "reject"):
            self.assertEqual(row[f"expected_{category}_observed_{category}"], 1)
        self.assertEqual((row["addition_f1"], row["removal_f1"], row["strict_reversal"]), (1, 1, 1))

    def test_absent_reversed_and_spurious_changes(self):
        none = self.evaluate(self.sa, self.sa)
        self.assertEqual((none["addition_precision"], none["addition_recall"], none["addition_f1"]), (None, 0, 0))
        self.assertEqual((none["both_empty"], none["any_change"], none["jaccard"]), (0, 0, 1))
        reversed_ = self.evaluate(self.sb, self.sa)
        self.assertEqual((reversed_["addition_f1"], reversed_["removal_f1"]), (0, 0))
        self.assertEqual(reversed_["expected_select_observed_deselect"], 1)
        spurious = self.evaluate(self.sa, self.sb | np.array([False, False, False, True, False, False]))
        self.assertEqual(spurious["expected_reject_observed_select"], 1)
        self.assertEqual(spurious["addition_precision"], 0.5)

    def test_no_expected_change_and_empty_jaccard(self):
        initial = np.array([False, False])
        final = np.array([True, False])
        self.assertEqual(changes(initial, initial, initial, final)["addition_f1"], 0)
        self.assertIsNone(changes(initial, initial, initial, final)["addition_recall"])
        self.assertIsNone(changes(initial, initial, initial, initial)["addition_f1"])
        row = self.evaluate(np.zeros(6, bool), np.zeros(6, bool))
        self.assertEqual((row["both_empty"], row["jaccard"]), (1, 1))

    def test_strict_reversal_ties_and_control(self):
        a, b = np.array([True, False, False]), np.array([False, True, True])
        sa, sb = np.array([0.5, 0.5, 0.1]), np.array([0.2, 0.7, 0.4])
        scores = reversals(a, b, sa, sb)
        self.assertEqual((scores["competing_pairs"], scores["a_score_ties"], scores["b_score_ties"]), (2, 1, 0))
        self.assertEqual((scores["a_correct_preference"], scores["b_correct_preference"], scores["strict_reversal"]),
                         (0.5, 1, 0.5))
        self.assertEqual(reversals(a, b, sa, sa)["strict_reversal"], 0)

    def test_swapping_criteria_preserves_combined_metrics(self):
        actual = self.sb | np.array([False, False, False, True, False, False])
        forward = self.evaluate(self.sa, actual)
        backward = switch_metrics(self.b, self.a, actual, self.sa, self.score_b, self.score_a)
        for key in ("expected", "actual", "tp", "precision", "recall", "f1"):
            self.assertEqual(forward[f"addition_{key}"], backward[f"removal_{key}"])
            self.assertEqual(forward[f"removal_{key}"], backward[f"addition_{key}"])
        self.assertEqual(forward["strict_reversal"], backward["strict_reversal"])

    def test_bootstrap_retains_every_comparison_for_the_pair(self):
        bootstrap = PairBootstrap(["a", "b"], enabled=True)
        bootstrap.draws = np.array([[0, 0], [1, 1], [1, 0]])
        samples = bootstrap.estimate([("a", 1, 1), ("a", 0, 1), ("a", 0, 1)])
        np.testing.assert_equal(samples, [1 / 3, np.nan, 1 / 3])
        self.assertEqual(bootstrap.interval(samples)["undefined_resamples"], 1)


if __name__ == "__main__":
    unittest.main()
