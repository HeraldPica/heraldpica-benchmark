"""EvaHan 2026 task A/C metrics — parity with the organisers' script.

Migrated from the old ``heraldglyph.recog.evahan`` test module. The original used pytest;
this copy uses the standard library ``unittest`` because pytest is not installed locally.
The GOLDEN cases and expected values are copied verbatim.
"""
from __future__ import annotations

import unittest

from heraldpica_benchmark.evahan import (
    calculate_char_metrics,
    calculate_edit_operations,
    evaluate_ocr,
    load_json_to_dict,
)

GOLDEN = [
    ("天地玄黃", "天地玄黃",
     {"cer": 0.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "ned": 0.0,
      "comprehensive_score": 1.0, "edit_distance": 0, "correct_chars": 4}),
    ("天地玄黃", "天地黃",
     {"cer": 0.25, "precision": 1.0, "recall": 0.75, "f1": 0.8571, "ned": 0.25,
      "comprehensive_score": 0.7821, "edit_distance": 1, "missing_chars": 1}),
    ("天地", "天地玄黃",
     {"cer": 1.0, "precision": 0.5, "recall": 1.0, "f1": 0.6667, "ned": 0.5,
      "comprehensive_score": 0.3, "edit_distance": 2, "extra_chars": 2}),
    ("天地玄黃", "天地元黃",
     {"cer": 0.25, "precision": 0.75, "recall": 0.75, "f1": 0.75, "ned": 0.25,
      "comprehensive_score": 0.75, "wrong_chars": 1}),
    ("", "",
     {"cer": 0.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "ned": 0.0,
      "comprehensive_score": 1.0}),
    ("", "天地",
     {"cer": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "ned": 1.0, "extra_chars": 2}),
    ("天地", "",
     {"cer": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "ned": 1.0, "missing_chars": 2}),
    ("子曰學而時習之不亦說乎", "子曰学而时习之不亦说乎",
     {"cer": 0.3636, "precision": 0.6364, "recall": 0.6364, "f1": 0.6364,
      "comprehensive_score": 0.6364, "wrong_chars": 4}),
    ("甲乙丙丁", "甲乙X丙丁",
     {"cer": 0.25, "precision": 0.8, "recall": 1.0, "f1": 0.8889, "ned": 0.2, "extra_chars": 1}),
]


class EvahanMetricTests(unittest.TestCase):
    def test_char_metrics_match_the_official_script(self):
        for ref, hyp, expected in GOLDEN:
            with self.subTest(ref=ref, hyp=hyp):
                metrics = calculate_char_metrics(ref, hyp)
                for key, value in expected.items():
                    self.assertEqual(metrics[key], value, f"{key}: {metrics[key]} != {value}")

    def test_edit_operations_decompose_like_the_official_script(self):
        self.assertEqual(calculate_edit_operations("天地玄黃", "天地黃"), (1, 1, 0, 0))
        self.assertEqual(calculate_edit_operations("天地", "天地玄黃"), (2, 0, 2, 0))
        self.assertEqual(calculate_edit_operations("天地玄黃", "天地元黃"), (1, 0, 0, 1))
        self.assertEqual(calculate_edit_operations("", ""), (0, 0, 0, 0))

    def test_overall_metrics_are_macro_averaged_after_rounding(self):
        ref = {"p1": "天地玄黃", "p2": "子曰學而時習之不亦說乎", "p3": "欽定四庫全書"}
        pred = {"p1": "天地黃", "p2": "子曰学而时习之不亦说乎"}
        result = evaluate_ocr(ref, pred)["overall_metrics"]
        self.assertEqual(result["overall_cer"], 0.5379)
        self.assertEqual(result["overall_precision"], 0.5455)
        self.assertEqual(result["overall_recall"], 0.4621)
        self.assertEqual(result["overall_f1"], 0.4978)
        self.assertEqual(result["overall_ned"], 0.5379)
        self.assertEqual(result["overall_comprehensive_score"], 0.4728)
        self.assertEqual(result["total_samples"], 3)
        self.assertEqual(result["total_correct_chars"], 10)


if __name__ == "__main__":
    unittest.main()
