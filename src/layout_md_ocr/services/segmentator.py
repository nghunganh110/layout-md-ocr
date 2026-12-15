"""YOLOv8 DocLayNet document layout segmentation service with NMS & reading-order sorting."""

from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any

from huggingface_hub import hf_hub_download
from PIL import Image

from layout_md_ocr.settings import settings

logger = logging.getLogger("layout_md_ocr.segmentator")

_model_lock = threading.Lock()
_model_instance: Any | None = None
_model_load_error: str | None = None


def download_model_to_dir(repo_id: str, filename: str, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=dest_dir,
    )


def is_model_loaded() -> bool:
    """Return True if the YOLOv8 segmentator model is loaded in memory."""
    return _model_instance is not None


def get_model_load_error() -> str | None:
    """Return the last model loading error message, if any."""
    return _model_load_error


def reset_segmentator_state() -> None:
    """Reset singleton state (intended for tests)."""
    global _model_instance, _model_load_error
    with _model_lock:
        _model_instance = None
        _model_load_error = None


def load_segmentator_model() -> Any:
    """Thread-safely download and load the YOLOv8 layout detector singleton."""
    global _model_instance, _model_load_error
    if _model_instance is not None:
        return _model_instance

    with _model_lock:
        if _model_instance is not None:
            return _model_instance
        try:
            from ultralytics import YOLO

            model_path = download_model_to_dir(
                settings.segmentator_repo,
                settings.segmentator_filename,
                settings.segmentator_models_dir,
            )
            _model_instance = YOLO(model_path)
            _model_load_error = None
            logger.info(
                "YOLOv8 segmentator model loaded",
                extra={"model_path": model_path},
            )
            return _model_instance
        except Exception as exc:
            _model_load_error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "Failed to load YOLOv8 segmentator model",
                extra={"error": _model_load_error},
            )
            raise


def preload_segmentator_model() -> bool:
    """Attempt to preload the segmentator during application startup."""
    try:
        load_segmentator_model()
        return True
    except Exception:  # noqa: BLE001
        return False


def _box_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = _box_area(box_a)
    area_b = _box_area(box_b)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _compute_containment(inner: list[float], outer: list[float]) -> float:
    """Fraction of `inner` area that lies inside `outer`."""
    inner_area = _box_area(inner)
    if inner_area <= 0.0:
        return 0.0
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / inner_area


def filter_and_suppress_detections(
    detections: list[dict[str, Any]],
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    containment_threshold: float = 0.85,
    min_box_area: float = 16.0,
) -> list[dict[str, Any]]:
    """Filter low-confidence/degenerate boxes and suppress overlapping/nested duplicates."""
    conf_th = settings.segmentator_conf if conf_threshold is None else conf_threshold
    iou_th = settings.segmentator_iou if iou_threshold is None else iou_threshold

    candidates: list[dict[str, Any]] = []
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(c) for c in bbox)
        if x2 <= x1 or y2 <= y1:
            continue
        if _box_area([x1, y1, x2, y2]) < min_box_area:
            continue
        conf = det.get("confidence")
        if conf is not None and float(conf) < conf_th:
            continue
        candidates.append(
            {
                **det,
                "bbox": [x1, y1, x2, y2],
                "confidence": float(conf) if conf is not None else 1.0,
            }
        )

    # Sort descending by confidence, then larger area as tiebreaker
    candidates.sort(
        key=lambda d: (d.get("confidence", 1.0), _box_area(d["bbox"])),
        reverse=True,
    )

    kept: list[dict[str, Any]] = []
    for cand in candidates:
        cand_box = cand["bbox"]
        cand_type = str(cand.get("type", "")).lower()
        suppressed = False
        for existing in kept:
            existing_box = existing["bbox"]
            existing_type = str(existing.get("type", "")).lower()
            if _compute_iou(cand_box, existing_box) >= iou_th:
                suppressed = True
                break
            # Suppress nested duplicates unless one is Picture and the other is Caption
            is_picture_caption_pair = {cand_type, existing_type} == {"picture", "caption"}
            if (
                not is_picture_caption_pair
                and _compute_containment(cand_box, existing_box) >= containment_threshold
            ):
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)

    return kept


def _sort_single_column(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort blocks top-to-bottom, grouping blocks on the same horizontal line left-to-right."""
    if len(blocks) <= 1:
        return list(blocks)

    by_top = sorted(blocks, key=lambda d: (d["bbox"][1], d["bbox"][0]))
    lines: list[list[dict[str, Any]]] = []

    for blk in by_top:
        y1, y2 = blk["bbox"][1], blk["bbox"][3]
        h = max(1.0, y2 - y1)
        placed = False
        for line in lines:
            ref = line[0]["bbox"]
            ref_h = max(1.0, ref[3] - ref[1])
            vertical_overlap = min(y2, ref[3]) - max(y1, ref[1])
            min_h = min(h, ref_h)
            if vertical_overlap > 0.5 * min_h and abs(y1 - ref[1]) <= 0.5 * max(h, ref_h):
                line.append(blk)
                placed = True
                break
        if not placed:
            lines.append([blk])

    ordered: list[dict[str, Any]] = []
    for line in lines:
        line.sort(key=lambda d: (d["bbox"][0], d["bbox"][1]))
        ordered.extend(line)
    return ordered


def _split_into_columns(blocks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group blocks in a horizontal band into disjoint left-to-right columns via x-projection."""
    if len(blocks) <= 1:
        return [blocks] if blocks else []

    # Shrink each box slightly on x to tolerate minor YOLO box jitter at column gutters
    intervals: list[tuple[float, float, dict[str, Any]]] = []
    for blk in blocks:
        x1, _, x2, _ = blk["bbox"]
        margin = min(8.0, 0.03 * max(1.0, x2 - x1))
        intervals.append((x1 + margin, x2 - margin, blk))

    intervals.sort(key=lambda item: (item[0], item[1]))

    columns: list[list[dict[str, Any]]] = []
    cur_col: list[dict[str, Any]] = [intervals[0][2]]
    cur_end = intervals[0][1]

    for sx1, sx2, blk in intervals[1:]:
        if sx1 > cur_end:
            columns.append(cur_col)
            cur_col = [blk]
            cur_end = sx2
        else:
            cur_col.append(blk)
            cur_end = max(cur_end, sx2)

    columns.append(cur_col)
    return columns


def sort_reading_order(
    detections: list[dict[str, Any]],
    page_width: float | None = None,
    page_height: float | None = None,
) -> list[dict[str, Any]]:
    """Sort layout blocks in natural human reading order (1-column, 2-column, and mixed layouts).

    Algorithm:
    1. Identify full-width spanning elements (e.g. banners, full-width titles, tables, footers)
       whose width exceeds 58% of the page/content width.
    2. Partition the page into horizontal bands separated vertically by spanning elements.
    3. Within each non-spanning band, project boxes onto the X-axis to detect disjoint columns
       (left-to-right), then sort blocks top-to-bottom inside each column.
    """
    if len(detections) <= 1:
        return list(detections)

    min_x = min(float(d["bbox"][0]) for d in detections)
    max_x = max(float(d["bbox"][2]) for d in detections)
    content_width = max(1.0, max_x - min_x)
    effective_width = max(content_width, float(page_width or 0.0))

    # A block is considered full-width spanning if it covers >=58% of content/page width
    # OR if its horizontal span overlaps the vertical center of a multi-column region.
    span_threshold = 0.58 * content_width
    page_span_threshold = 0.55 * effective_width

    spanning: list[dict[str, Any]] = []
    non_spanning: list[dict[str, Any]] = []

    for det in detections:
        x1, _, x2, _ = det["bbox"]
        w = float(x2) - float(x1)
        if w >= span_threshold or w >= page_span_threshold:
            spanning.append(det)
        else:
            non_spanning.append(det)

    # If no spanning elements exist, sort the whole page as a single band
    if not spanning:
        columns = _split_into_columns(non_spanning)
        if len(columns) > 1:
            result: list[dict[str, Any]] = []
            for col in columns:
                result.extend(_sort_single_column(col))
            return result
        return _sort_single_column(non_spanning)

    # Sort spanning elements top-to-bottom to act as band dividers
    spanning.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))

    # Assign each non-spanning block to a horizontal band relative to spanning blocks
    # Band i sits above spanning[i]; band len(spanning) sits below the last spanning block.
    bands: list[list[dict[str, Any]]] = [[] for _ in range(len(spanning) + 1)]
    for blk in non_spanning:
        blk_cy = 0.5 * (float(blk["bbox"][1]) + float(blk["bbox"][3]))
        placed_band = len(spanning)
        for idx, sp in enumerate(spanning):
            sp_cy = 0.5 * (float(sp["bbox"][1]) + float(sp["bbox"][3]))
            if blk_cy < sp_cy:
                placed_band = idx
                break
        bands[placed_band].append(blk)

    ordered: list[dict[str, Any]] = []
    for idx, band_blocks in enumerate(bands):
        if band_blocks:
            columns = _split_into_columns(band_blocks)
            if len(columns) > 1:
                for col in columns:
                    ordered.extend(_sort_single_column(col))
            else:
                ordered.extend(_sort_single_column(band_blocks))
        if idx < len(spanning):
            ordered.append(spanning[idx])

    return ordered


def run_segmentation(
    img: Image.Image | bytes | str,
    conf: float | None = None,
    iou: float | None = None,
    sort_order: bool = True,
) -> list[dict[str, Any]]:
    """Detect document layout blocks (`type`, `bbox`, `confidence`) with NMS and reading order."""
    model = load_segmentator_model()
    if isinstance(img, bytes):
        source: Any = Image.open(io.BytesIO(img)).convert("RGB")
    elif isinstance(img, Image.Image):
        source = img
    elif isinstance(img, str):
        source = Image.open(img).convert("RGB")
    else:
        raise TypeError(f"Unsupported image type for segmentation: {type(img).__name__}")

    page_width, page_height = source.size
    conf_th = settings.segmentator_conf if conf is None else conf
    iou_th = settings.segmentator_iou if iou is None else iou

    results = model(
        source=[source],
        conf=conf_th,
        iou=iou_th,
        show_labels=False,
        show_conf=False,
        show_boxes=False,
        verbose=False,
    )
    result = results[0]

    raw_detections: list[dict[str, Any]] = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy.tolist()[0]
        label_id = int(box.cls.tolist()[0])
        raw_detections.append(
            {
                "type": result.names[label_id],
                "bbox": [x1, y1, x2, y2],
                "confidence": float(box.conf.tolist()[0]),
            }
        )

    filtered = filter_and_suppress_detections(
        raw_detections,
        conf_threshold=conf_th,
        iou_threshold=iou_th,
    )
    if sort_order:
        return sort_reading_order(filtered, page_width=page_width, page_height=page_height)
    return filtered
