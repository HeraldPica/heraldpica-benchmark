"""Risk–coverage and rejection metrics for a 27k-class recognizer.

A single accuracy number hides the only thing that matters for deployment: **at what
coverage**. Two systems can both be 97% on clean-val and behave completely differently when
you let only the confident half answer.

Definitions used here (standard selective-prediction terms):

    coverage      fraction of *positives* (real characters) the model agrees to answer
    risk          error rate on the accepted subset  = 1 - accuracy@coverage
    AURC          area under risk–coverage, lower is better;
                  normalized by the overall error rate so 1.0 = "no better than random order"
    neg_accept    fraction of negatives (non-characters) the model still answers at that
                  threshold — this is the number that decides whether 拒识 is real

Why not just report "rejection rate": a model that rejects everything has 100% rejection and
zero utility. Rejection is only meaningful at a stated coverage on positives.
"""
from __future__ import annotations

import numpy as np


def risk_coverage(scores: np.ndarray, correct: np.ndarray) -> dict[str, np.ndarray]:
    """Return coverage/accuracy/risk curves when answering by descending score.

    ``scores`` and ``correct`` are per-sample, aligned, length N.
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if scores.shape != correct.shape:
        raise ValueError(f"shape mismatch: {scores.shape} vs {correct.shape}")
    if scores.size == 0:
        return {"coverage": np.zeros(0), "accuracy": np.zeros(0), "risk": np.zeros(0)}
    order = np.argsort(-scores)
    hits = correct[order].astype(np.float64)
    cumulative = np.cumsum(hits)
    counts = np.arange(1, len(hits) + 1)
    accuracy = cumulative / counts
    return {"coverage": counts / len(hits), "accuracy": accuracy, "risk": 1 - accuracy}


def aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk–coverage curve, normalized by the overall error rate.

    0 = perfect ordering (all correct first), 1 = no better than random ordering.
    """
    correct = np.asarray(correct, dtype=bool)
    if correct.size == 0:
        return 0.0
    curve = risk_coverage(scores, correct)
    risk = curve["risk"]
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = getattr(np, "trapz")
    area = float(trapezoid(risk, curve["coverage"]))
    base = float(1 - correct.mean())
    return 0.0 if base <= 0 else area / base


def threshold_for_coverage(scores: np.ndarray, coverage: float) -> float:
    """Score threshold that accepts approximately ``coverage`` of the positives."""
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return float("inf")
    keep = max(1, int(round(len(scores) * coverage)))
    return float(np.sort(scores)[::-1][keep - 1])


def rejection_report(
    pos_scores: np.ndarray,
    pos_correct: np.ndarray,
    neg_scores: np.ndarray,
    coverages: tuple[float, ...] = (0.95, 0.90, 0.80),
) -> dict:
    """Selective-prediction report at fixed positive coverages.

    Positives: labelled characters. Negatives: crops that are not characters. A useful
    recognizer keeps accuracy high as coverage drops *and* pushes ``neg_accept`` down.
    """
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    pos_correct = np.asarray(pos_correct, dtype=bool)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)

    curve = risk_coverage(pos_scores, pos_correct)
    report = {
        "samples": {"positive": int(pos_scores.size), "negative": int(neg_scores.size)},
        "overallAccuracy": round(float(pos_correct.mean()), 4) if pos_correct.size else 0.0,
        "aurc": round(aurc(pos_scores, pos_correct), 4),
        "operatingPoints": [],
    }
    for coverage in coverages:
        threshold = threshold_for_coverage(pos_scores, coverage)
        keep = pos_scores >= threshold
        accepted_accuracy = float(pos_correct[keep].mean()) if keep.any() else 0.0
        neg_accept = float((neg_scores >= threshold).mean()) if neg_scores.size else 0.0
        report["operatingPoints"].append({
            "coverage": coverage,
            "threshold": round(threshold, 6),
            "accepted": int(keep.sum()),
            "accuracy": round(accepted_accuracy, 4),
            "risk": round(1 - accepted_accuracy, 4),
            "negAcceptRate": round(neg_accept, 4),
            "negRejectRate": round(1 - neg_accept, 4),
        })
    report["aurcReference"] = {
        "note": "AURC 用总体错误率归一化；1.0 = 排序与随机等价",
        "riskCoveragePoints": int(curve["coverage"].size),
    }
    return report


def score_variants(logits: np.ndarray) -> dict[str, np.ndarray]:
    """Three post-hoc confidence scores, all computable without retraining.

    Every value is oriented so that **higher = more confident**; otherwise a "sort by score"
    would accept the least confident samples first (entropy and energy are naturally reversed).
    """
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)
    energy = np.log(np.exp(shifted).sum(axis=1)) + logits.max(axis=1)
    return {
        "maxprob": probs.max(axis=1),
        "neg_entropy": -entropy,
        "neg_energy": -energy,
    }
