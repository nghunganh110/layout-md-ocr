"""Standard OCR (CER/WER), structured extraction (Field F1/EM), and latency metrics."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

_WS_RE = re.compile(r"\s+")


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        a_item = seq_a[i - 1]
        for j in range(1, len_b + 1):
            cost = 0 if a_item == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[len_b]


def _normalize_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate = edit_distance(ref_chars, hyp_chars) / len(ref_chars)."""
    ref = _normalize_whitespace(reference)
    hyp = _normalize_whitespace(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate = edit_distance(ref_words, hyp_words) / len(ref_words)."""
    ref_words = _normalize_whitespace(reference).split()
    hyp_words = _normalize_whitespace(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def _normalize_field_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return f"{val:.10g}"
    return _normalize_whitespace(str(val)).lower()


def flatten_fields(data: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested JSON dict/list into leaf path -> normalized string value."""
    out: dict[str, str] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                out.update(flatten_fields(value, path))
            elif value is not None:
                out[path] = _normalize_field_value(value)
    elif isinstance(data, list):
        for idx, value in enumerate(data):
            path = f"{prefix}[{idx}]"
            if isinstance(value, (dict, list)):
                out.update(flatten_fields(value, path))
            elif value is not None:
                out[path] = _normalize_field_value(value)
    elif prefix and data is not None:
        out[prefix] = _normalize_field_value(data)
    return out


def compute_field_metrics(
    reference_data: dict[str, Any], predicted_data: dict[str, Any]
) -> dict[str, Any]:
    """Compute Field Precision, Recall, F1, and Exact Match for structured JSON extraction."""
    ref_flat = flatten_fields(reference_data)
    pred_flat = flatten_fields(predicted_data)

    ref_keys = set(ref_flat.keys())
    pred_keys = set(pred_flat.keys())
    matched = sum(1 for k in (ref_keys & pred_keys) if ref_flat[k] == pred_flat[k])

    precision = matched / len(pred_keys) if pred_keys else (1.0 if not ref_keys else 0.0)
    recall = matched / len(ref_keys) if ref_keys else (1.0 if not pred_keys else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_match = 1.0 if (ref_flat == pred_flat) else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_match": exact_match,
        "matched_fields": matched,
        "reference_fields": len(ref_keys),
        "predicted_fields": len(pred_keys),
    }


def compute_bbox_iou(box_a: list[int | float], box_b: list[int | float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_bbox_grounding_rate(
    predicted_fields: list[dict[str, Any]],
    expected_bboxes: dict[str, list[int]],
    iou_threshold: float = 0.5,
) -> float:
    """Fraction of expected fields whose grounded bbox matches ground truth at >= iou_threshold."""
    if not expected_bboxes:
        return 1.0
    pred_map = {f["field_path"]: f.get("bbox") for f in predicted_fields}
    hits = 0
    for path, gt_box in expected_bboxes.items():
        pred_box = pred_map.get(path)
        if pred_box and compute_bbox_iou(pred_box, gt_box) >= iou_threshold:
            hits += 1
    return round(hits / len(expected_bboxes), 4)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (e.g. pct=50 or pct=95)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    weight = rank - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 2)
