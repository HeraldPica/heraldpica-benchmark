"""EvaHan 2026 task A/C metrics: CER, precision/recall/F1, NED.

This is a **byte-for-byte port** of the organisers' ``task_a_c_eva.py``:

    https://github.com/GoThereGit/EvaHan/blob/main/task_a_c_eva.py

Parity matters more than elegance here. Two details are part of the contract and easy to
"improve" by accident:

1. Per-sample metrics are **rounded to 4 decimals before averaging** — the official script
   sums the rounded values, so a micro-averaged rewrite produces slightly different numbers.
2. The edit decomposition is greedy in the order delete → insert → replace; ties go to
   delete. That changes the precision/recall split on ambiguous alignments.

Do not refactor these two points without re-running the parity tests in
``tests/test_evahan_metrics.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RECORD_FIELDS = ("image_path", "text")


def calculate_edit_operations(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """Return ``(distance, deletions, insertions, replacements)`` for ref → hyp."""
    m, n = len(ref), len(hyp)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(n + 1)] for _ in range(m + 1)
    ]

    for j in range(n + 1):
        dp[0][j] = (j, 0, j, 0)
    for i in range(m + 1):
        dp[i][0] = (i, i, 0, 0)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            del_dist, del_del, del_ins, del_rep = dp[i - 1][j]
            ins_dist, ins_del, ins_ins, ins_rep = dp[i][j - 1]
            rep_dist, rep_del, rep_ins, rep_rep = dp[i - 1][j - 1]

            del_total = del_dist + 1
            ins_total = ins_dist + 1
            rep_total = rep_dist + 1
            min_total = min(del_total, ins_total, rep_total)
            if min_total == del_total:
                dp[i][j] = (del_total, del_del + 1, del_ins, del_rep)
            elif min_total == ins_total:
                dp[i][j] = (ins_total, ins_del, ins_ins + 1, ins_rep)
            else:
                dp[i][j] = (rep_total, rep_del, rep_ins, rep_rep + 1)

    return dp[m][n]


def calculate_char_metrics(ref: str, hyp: str) -> dict[str, Any]:
    """Per-sample metrics, rounded exactly like the official script."""
    ref_len, hyp_len = len(ref), len(hyp)
    edit_dist, del_num, ins_num, rep_num = calculate_edit_operations(ref, hyp)

    if ref_len == 0:
        cer = 1.0 if hyp_len > 0 else 0.0
    else:
        cer = edit_dist / ref_len

    correct_chars = max(0, ref_len - del_num - rep_num)

    if hyp_len == 0:
        precision = 0.0 if ref_len > 0 else 1.0
    else:
        precision = correct_chars / hyp_len

    if ref_len == 0:
        recall = 0.0 if hyp_len > 0 else 1.0
    else:
        recall = correct_chars / ref_len

    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    max_len = max(ref_len, hyp_len)
    ned = 0.0 if max_len == 0 else edit_dist / max_len
    comprehensive = (1 - cer) * 0.5 + f1 * 0.3 + (1 - ned) * 0.2

    return {
        "cer": round(cer, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ned": round(ned, 4),
        "comprehensive_score": round(comprehensive, 4),
        "edit_distance": edit_dist,
        "correct_chars": correct_chars,
        "missing_chars": del_num,
        "extra_chars": ins_num,
        "wrong_chars": rep_num,
    }


def load_json_to_dict(path: str | Path) -> dict[str, str]:
    """Read ``[{"image_path": ..., "text": ...}]`` into ``{image_path: text}``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a JSON array, got {type(payload).__name__}")
    result: dict[str, str] = {}
    duplicates: set[str] = set()
    for index, sample in enumerate(payload):
        if not isinstance(sample, dict) or not all(key in sample for key in RECORD_FIELDS):
            raise ValueError(f"{path}: entry {index + 1} lacks image_path/text: {sample}")
        image_path = sample["image_path"]
        if image_path in result:
            duplicates.add(image_path)
        result[image_path] = sample["text"]
    if duplicates:
        print(f"note: {len(duplicates)} duplicate image_path entries; last occurrence wins")
    return result


def evaluate_ocr(
    ref: str | Path | dict[str, str],
    pred: str | Path | dict[str, str],
) -> dict[str, Any]:
    """Score predictions against references; macro averages, official parity.

    Missing predictions count as an empty string, extra predictions are ignored — same as
    the official script.
    """
    ref_dict = ref if isinstance(ref, dict) else load_json_to_dict(ref)
    pred_dict = pred if isinstance(pred, dict) else load_json_to_dict(pred)

    ref_images, pred_images = set(ref_dict), set(pred_dict)
    missing_in_pred = ref_images - pred_images
    extra_in_pred = pred_images - ref_images

    total_cer = total_precision = total_recall = total_f1 = 0.0
    total_ned = total_comprehensive = 0.0
    total_edit = total_correct = total_missing = total_extra = total_wrong = 0
    total_ref_chars = total_hyp_chars = 0
    details: list[dict[str, Any]] = []

    for image_path in ref_images:
        ref_text = ref_dict[image_path]
        hyp_text = pred_dict.get(image_path, "")
        metrics = calculate_char_metrics(ref_text, hyp_text)

        total_cer += metrics["cer"]
        total_precision += metrics["precision"]
        total_recall += metrics["recall"]
        total_f1 += metrics["f1"]
        total_ned += metrics["ned"]
        total_comprehensive += metrics["comprehensive_score"]
        total_edit += metrics["edit_distance"]
        total_correct += metrics["correct_chars"]
        total_missing += metrics["missing_chars"]
        total_extra += metrics["extra_chars"]
        total_wrong += metrics["wrong_chars"]
        total_ref_chars += len(ref_text)
        total_hyp_chars += len(hyp_text)

        details.append({
            "image": image_path,
            "ref_text": ref_text,
            "pred_text": hyp_text,
            "ref_length": len(ref_text),
            "pred_length": len(hyp_text),
            "correct_chars": metrics["correct_chars"],
            "cer": metrics["cer"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "ned": metrics["ned"],
            "comprehensive_score": metrics["comprehensive_score"],
            "missing_chars": metrics["missing_chars"],
            "extra_chars": metrics["extra_chars"],
            "wrong_chars": metrics["wrong_chars"],
            "edit_distance": metrics["edit_distance"],
        })

    total_samples = len(ref_images)
    denominator = total_samples if total_samples > 0 else 1
    total_errors = total_missing + total_extra + total_wrong

    return {
        "data_check": {
            "ref_sample_count": len(ref_images),
            "pred_sample_count": len(pred_images),
            "missing_in_pred": len(missing_in_pred),
            "extra_in_pred": len(extra_in_pred),
            "matched_sample_count": len(ref_images & pred_images),
        },
        "overall_metrics": {
            "overall_cer": round(total_cer / denominator, 4) if total_samples else 0.0,
            "overall_precision": round(total_precision / denominator, 4) if total_samples else 0.0,
            "overall_recall": round(total_recall / denominator, 4) if total_samples else 0.0,
            "overall_f1": round(total_f1 / denominator, 4) if total_samples else 0.0,
            "overall_ned": round(total_ned / denominator, 4) if total_samples else 0.0,
            "overall_comprehensive_score": (
                round(total_comprehensive / denominator, 4) if total_samples else 0.0
            ),
            "total_samples": total_samples,
            "total_ref_chars": total_ref_chars,
            "total_hyp_chars": total_hyp_chars,
            "total_correct_chars": total_correct,
            "total_edit_distance": total_edit,
        },
        "error_statistics": {
            "total_missing": total_missing,
            "total_extra": total_extra,
            "total_wrong": total_wrong,
            "missing_ratio": round(total_missing / total_errors, 4) if total_errors else 0.0,
            "extra_ratio": round(total_extra / total_errors, 4) if total_errors else 0.0,
            "wrong_ratio": round(total_wrong / total_errors, 4) if total_errors else 0.0,
        },
        "sample_details": details,
    }