"""Tests for YOLOv8 segmentator NMS filtering and reading-order sorting."""

from __future__ import annotations

from layout_md_ocr.services.segmentator import (
    filter_and_suppress_detections,
    sort_reading_order,
)


def test_filter_and_suppress_removes_low_conf_and_overlapping_boxes() -> None:
    detections = [
        {"type": "Text", "bbox": [10, 10, 200, 60], "confidence": 0.92},
        # High IoU duplicate with lower confidence -> should be suppressed
        {"type": "Text", "bbox": [12, 12, 198, 58], "confidence": 0.70},
        # Below confidence threshold -> should be dropped
        {"type": "Text", "bbox": [10, 100, 200, 150], "confidence": 0.10},
        # Degenerate zero-area box -> should be dropped
        {"type": "Text", "bbox": [50, 50, 50, 80], "confidence": 0.99},
        # Nested duplicate inside first box -> should be suppressed
        {"type": "Text", "bbox": [20, 15, 180, 55], "confidence": 0.65},
        # Distinct valid block -> should be kept
        {"type": "Table", "bbox": [10, 200, 400, 350], "confidence": 0.88},
    ]

    kept = filter_and_suppress_detections(detections, conf_threshold=0.25, iou_threshold=0.45)
    assert len(kept) == 2
    assert kept[0]["type"] == "Text"
    assert kept[1]["type"] == "Table"


def test_filter_preserves_picture_and_caption_pair() -> None:
    detections = [
        {"type": "Picture", "bbox": [50, 50, 450, 350], "confidence": 0.95},
        {"type": "Caption", "bbox": [60, 310, 440, 345], "confidence": 0.82},
    ]
    kept = filter_and_suppress_detections(detections, conf_threshold=0.25, iou_threshold=0.45)
    assert len(kept) == 2
    assert {d["type"] for d in kept} == {"Picture", "Caption"}


def test_sort_reading_order_single_column_and_same_line() -> None:
    detections = [
        {"type": "Text", "bbox": [50, 220, 750, 280], "id": "p2"},
        {"type": "Title", "bbox": [50, 20, 750, 70], "id": "title"},
        {"type": "Text", "bbox": [420, 100, 750, 140], "id": "meta_right"},
        {"type": "Text", "bbox": [50, 102, 360, 142], "id": "meta_left"},
        {"type": "Text", "bbox": [50, 160, 750, 210], "id": "p1"},
    ]
    ordered = sort_reading_order(detections, page_width=800, page_height=1000)
    assert [d["id"] for d in ordered] == ["title", "meta_left", "meta_right", "p1", "p2"]


def test_sort_reading_order_two_column_with_full_width_header_and_footer() -> None:
    detections = [
        # Shuffled intentionally
        {"type": "Page-footer", "bbox": [40, 930, 960, 970], "id": "footer"},
        {"type": "Text", "bbox": [520, 320, 950, 480], "id": "right_2"},
        {"type": "Text", "bbox": [40, 320, 470, 480], "id": "left_2"},
        {"type": "Title", "bbox": [40, 30, 960, 100], "id": "title"},
        {"type": "Text", "bbox": [520, 130, 950, 300], "id": "right_1"},
        {"type": "Table", "bbox": [40, 520, 960, 700], "id": "full_table"},
        {"type": "Text", "bbox": [40, 130, 470, 300], "id": "left_1"},
        {"type": "Text", "bbox": [520, 730, 950, 890], "id": "bottom_right"},
        {"type": "Text", "bbox": [40, 730, 470, 890], "id": "bottom_left"},
    ]

    ordered = sort_reading_order(detections, page_width=1000, page_height=1000)
    assert [d["id"] for d in ordered] == [
        "title",
        "left_1",
        "left_2",
        "right_1",
        "right_2",
        "full_table",
        "bottom_left",
        "bottom_right",
        "footer",
    ]


def test_sort_reading_order_pure_two_column_without_header() -> None:
    detections = [
        {"type": "Text", "bbox": [520, 50, 950, 200], "id": "r1"},
        {"type": "Text", "bbox": [40, 230, 470, 400], "id": "l2"},
        {"type": "Text", "bbox": [520, 230, 950, 400], "id": "r2"},
        {"type": "Text", "bbox": [40, 50, 470, 200], "id": "l1"},
    ]
    ordered = sort_reading_order(detections, page_width=1000, page_height=600)
    assert [d["id"] for d in ordered] == ["l1", "l2", "r1", "r2"]
