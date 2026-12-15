"""Tests for eval/metrics.py (CER, WER, Field F1, Exact Match, Bbox Grounding, percentiles)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import (
    compute_bbox_grounding_rate,
    compute_cer,
    compute_field_metrics,
    compute_wer,
    percentile,
)


def test_cer_and_wer_exact_and_partial() -> None:
    assert compute_cer("Hóa đơn GTGT", "Hóa đơn GTGT") == 0.0
    assert compute_wer("Hóa đơn GTGT", "Hóa đơn GTGT") == 0.0

    # 1 substitution in 10 chars -> CER = 0.1
    assert round(compute_cer("abcdefghij", "abcdefghiX"), 4) == 0.1
    # 1 wrong word in 4 words -> WER = 0.25
    assert round(compute_wer("one two three four", "one two X four"), 4) == 0.25


def test_field_metrics_f1_and_exact_match() -> None:
    ref = {
        "invoice_number": "HD-001",
        "total_amount": 1650000.0,
        "items": [{"description": "API", "amount": 1500000}],
    }
    exact = {
        "invoice_number": "HD-001",
        "total_amount": 1650000,
        "items": [{"description": "API", "amount": 1500000.0}],
    }
    res_exact = compute_field_metrics(ref, exact)
    assert res_exact["f1"] == 1.0
    assert res_exact["exact_match"] == 1.0

    partial = {
        "invoice_number": "HD-001",
        "total_amount": 999999.0,  # mismatch
        "items": [{"description": "API", "amount": 1500000.0}],
    }
    res_partial = compute_field_metrics(ref, partial)
    assert res_partial["matched_fields"] == 3
    assert res_partial["reference_fields"] == 4
    assert res_partial["f1"] == 0.75
    assert res_partial["exact_match"] == 0.0


def test_bbox_grounding_rate_and_percentiles() -> None:
    pred_fields = [
        {"field_path": "invoice_number", "bbox": [40, 120, 480, 175]},
        {"field_path": "total_amount", "bbox": [0, 0, 10, 10]},  # wrong box
    ]
    expected = {
        "invoice_number": [42, 120, 478, 174],
        "total_amount": [460, 900, 960, 975],
    }
    assert compute_bbox_grounding_rate(pred_fields, expected, iou_threshold=0.5) == 0.5

    vals = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert percentile(vals, 50) == 300.0
    assert percentile(vals, 95) == 480.0
