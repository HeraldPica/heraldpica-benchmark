from __future__ import annotations

import unittest

from heraldpica_benchmark.holdout import (
    HISTORICAL_EIGHT_GROUPS,
    HoldoutError,
    check_book_isolation,
)


class HoldoutIsolationTests(unittest.TestCase):
    def test_disjoint_books_are_isolated(self) -> None:
        report = check_book_isolation(
            {
                "train": [{"book_id": "book-a", "page_id": "p1"}, {"book_id": "book-b", "page_id": "p2"}],
                "test": [{"book_id": "book-c", "page_id": "p9"}],
            }
        )
        self.assertEqual(report["verdict"], "isolated")
        self.assertEqual(report["books_spanning_splits"], 0)
        self.assertEqual(report["pages_spanning_splits"], 0)
        self.assertTrue(report["can_be_formal_holdout"])

    def test_same_book_different_pages_is_contaminated_not_isolated(self) -> None:
        report = check_book_isolation(
            {
                "train": [{"book_id": "book-a", "page_id": "p1"}],
                "test": [{"book_id": "book-a", "page_id": "p2"}],
            }
        )
        self.assertEqual(report["verdict"], "contaminated")
        self.assertEqual(report["books_spanning_splits"], 1)
        self.assertFalse(report["can_be_formal_holdout"])
        self.assertEqual(report["shared_books"], ["book-a"])
        self.assertEqual(HISTORICAL_EIGHT_GROUPS["count"], 8)
        self.assertFalse(HISTORICAL_EIGHT_GROUPS["upgraded"])
        self.assertEqual(HISTORICAL_EIGHT_GROUPS["status"], "insufficient-evidence")

    def test_one_split_is_unknown_and_missing_book_id_is_rejected(self) -> None:
        self.assertEqual(check_book_isolation({"train": [{"book_id": "book-a"}]})["verdict"], "unknown")
        with self.assertRaises(HoldoutError):
            check_book_isolation({"train": [{"page_id": "p1"}], "test": [{"book_id": "book-b"}]})


if __name__ == "__main__":
    unittest.main()
