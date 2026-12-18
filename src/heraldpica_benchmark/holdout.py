"""Formal holdout book-isolation gate; missing evidence never becomes isolated."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

HISTORICAL_EIGHT_GROUPS = {
    "label": "historical eight groups",
    "count": 8,
    "status": "insufficient-evidence",
    "formal_heldout": False,
    "upgraded": False,
    "reason": "No complete book-isolation/version evidence; status is not upgraded by this round's checks.",
}


class HoldoutError(ValueError):
    """Missing identity required to evaluate isolation."""


def check_book_isolation(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Return isolated only when no book (and no page) spans multiple non-empty splits.

    One split alone yields ``unknown`` rather than vacuous isolation.  Page ids
    are checked when present, but book ids are mandatory: page-level separation
    cannot prove independent books.
    """
    if not isinstance(splits, Mapping) or not splits:
        raise HoldoutError("split mapping must not be empty")
    nonempty = {name: list(records) for name, records in splits.items() if records}
    if len(nonempty) < 2:
        return {
            "verdict": "unknown",
            "reason": "fewer than two non-empty splits",
            "book_counts": {name: len(rows) for name, rows in nonempty.items()},
            "books_spanning_splits": None,
            "pages_spanning_splits": None,
        }
    book_splits: dict[str, set[str]] = defaultdict(set)
    page_splits: dict[str, set[str]] = defaultdict(set)
    for split, records in nonempty.items():
        for position, record in enumerate(records):
            book = record.get("book_id")
            if not isinstance(book, str) or not book.strip():
                raise HoldoutError(f"{split} record {position} is missing book_id")
            book_splits[book].add(split)
            page = record.get("page_id")
            if isinstance(page, str) and page:
                page_splits[page].add(split)
    shared_books = sorted(book for book, names in book_splits.items() if len(names) > 1)
    shared_pages = sorted(page for page, names in page_splits.items() if len(names) > 1)
    isolated = not shared_books and not shared_pages
    return {
        "verdict": "isolated" if isolated else "contaminated",
        "book_counts": {name: len(rows) for name, rows in nonempty.items()},
        "distinct_books": len(book_splits),
        "books_spanning_splits": len(shared_books),
        "pages_spanning_splits": len(shared_pages),
        "shared_books": shared_books,
        "shared_pages": shared_pages,
        "can_be_formal_holdout": isolated,
        "historical_eight_groups": dict(HISTORICAL_EIGHT_GROUPS),
    }
