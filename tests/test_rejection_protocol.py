"""Selective-prediction metrics: risk–coverage, AURC, and rejection at fixed coverage.

Migrated with ``heraldpica_ocr.recog.protocol`` from the old
``heraldglyph.recog.protocol`` module. The original used pytest; this copy uses the
standard library ``unittest`` because pytest is not installed in the local runtime.
Assertion cases are preserved.
"""
from __future__ import annotations

import unittest

import numpy as np

from heraldpica_benchmark.protocol import (
    aurc,
    rejection_report,
    risk_coverage,
    score_variants,
    threshold_for_coverage,
)


class RejectionProtocolTests(unittest.TestCase):
    def test_perfect_ordering_has_zero_risk_at_every_coverage(self):
        scores = np.arange(100, 0, -1, dtype=float)
        correct = np.ones(100, dtype=bool)
        curve = risk_coverage(scores, correct)
        self.assertTrue(np.allclose(curve["accuracy"], 1.0))
        self.assertEqual(aurc(scores, correct), 0.0)

    def test_random_ordering_is_aurc_one(self):
        scores = np.zeros(100)
        correct = np.array([True, False] * 50)
        self.assertAlmostEqual(aurc(scores, correct), 1.0, delta=0.1)

    def test_worst_ordering_is_worse_than_random(self):
        scores = np.arange(100, dtype=float)
        correct = np.array([True] * 50 + [False] * 50)
        self.assertGreater(aurc(scores, correct), 1.0)

    def test_threshold_for_coverage_picks_the_right_quantile(self):
        scores = np.arange(100, dtype=float)
        self.assertEqual(threshold_for_coverage(scores, 0.90), 10.0)
        self.assertEqual(threshold_for_coverage(scores, 1.0), 0.0)
        with self.assertRaises(ValueError):
            threshold_for_coverage(scores, 0.0)

    def test_rejection_report_separates_positives_from_negatives(self):
        pos_scores = np.arange(100, dtype=float)
        pos_correct = np.ones(100, dtype=bool)
        neg_scores = np.full(20, -1.0)
        report = rejection_report(pos_scores, pos_correct, neg_scores, coverages=(0.90,))
        point = report["operatingPoints"][0]
        self.assertEqual(point["coverage"], 0.90)
        self.assertEqual(point["accepted"], 90)
        self.assertEqual(point["accuracy"], 1.0)
        self.assertEqual(point["negAcceptRate"], 0.0)
        self.assertEqual(point["negRejectRate"], 1.0)

    def test_rejection_report_counts_negatives_above_threshold(self):
        pos_scores = np.array([10.0, 9.0, 8.0, 7.0])
        pos_correct = np.ones(4, dtype=bool)
        neg_scores = np.array([9.5, 6.0, 5.0, 11.0])
        report = rejection_report(pos_scores, pos_correct, neg_scores, coverages=(0.75,))
        point = report["operatingPoints"][0]
        self.assertEqual(point["threshold"], 8.0)
        self.assertEqual(point["negAcceptRate"], 0.5)

    def test_score_variants_on_confident_and_flat_logits(self):
        confident = np.array([[50.0, 0.0, 0.0]])
        flat = np.zeros((1, 3))
        variants = score_variants(np.vstack([confident, flat]))
        self.assertGreater(variants["maxprob"][0], 0.999)
        self.assertGreater(variants["neg_entropy"][0], -1e-6)
        self.assertAlmostEqual(variants["maxprob"][1], 1 / 3)
        self.assertAlmostEqual(variants["neg_entropy"][1], -np.log(3))
        self.assertAlmostEqual(variants["neg_energy"][1], -np.log(3))
        self.assertGreater(variants["neg_entropy"][0], variants["neg_entropy"][1])

    def test_risk_coverage_handles_empty_input(self):
        curve = risk_coverage(np.zeros(0), np.zeros(0, dtype=bool))
        self.assertEqual(curve["coverage"].size, 0)
        self.assertEqual(rejection_report(np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0))["aurc"], 0.0)


if __name__ == "__main__":
    unittest.main()
