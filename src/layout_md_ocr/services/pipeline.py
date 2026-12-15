"""Shared async page OCR pipeline with concurrency control and Markdown assembly."""

from __future__ import annotations

import asyncio
import io
import logging
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from PIL import Image

from layout_md_ocr.schemas.response import ObjectBlock, TokenUsage
from layout_md_ocr.services.segmentator import run_segmentation
from layout_md_ocr.services.vlm import VLMResult, VLMService
from layout_md_ocr.settings import settings
from layout_md_ocr.utils.image import pad_to_multiple_of_28

logger = logging.getLogger("layout_md_ocr.pipeline")

ALLOWED_OCR_TYPES: frozenset[str] = frozenset(
    {
        "text",
        "caption",
        "section-header",
        "footnote",
        "formula",
        "table",
        "list-item",
        "page-header",
        "page-footer",
        "title",
    }
)

_vlm_service: VLMService | None = None
_loop_vlm_semaphores: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()
_loop_page_semaphores: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()


def get_vlm_service() -> VLMService:
    """Lazily initialize and return the stateless AsyncOpenAI VLM service singleton."""
    global _vlm_service
    if _vlm_service is None:
        _vlm_service = VLMService()
    return _vlm_service


def set_vlm_service(service: VLMService | None) -> None:
    """Override or reset the VLM service singleton (useful for testing)."""
    global _vlm_service
    _vlm_service = service


async def close_vlm_service() -> None:
    """Close the VLM service singleton if initialized."""
    global _vlm_service
    if _vlm_service is not None:
        await _vlm_service.aclose()
        _vlm_service = None


def get_vlm_semaphore(limit: int | None = None) -> asyncio.Semaphore:
    """Return the event-loop-scoped VLM concurrency semaphore."""
    loop = asyncio.get_running_loop()
    target = limit if limit is not None else settings.max_vlm_concurrency
    entry = _loop_vlm_semaphores.get(loop)
    if entry is None or entry[0] != target:
        sem = asyncio.Semaphore(target)
        _loop_vlm_semaphores[loop] = (target, sem)
        return sem
    return entry[1]


def get_page_semaphore(limit: int | None = None) -> asyncio.Semaphore:
    """Return the event-loop-scoped PDF page concurrency semaphore."""
    loop = asyncio.get_running_loop()
    target = limit if limit is not None else settings.max_page_concurrency
    entry = _loop_page_semaphores.get(loop)
    if entry is None or entry[0] != target:
        sem = asyncio.Semaphore(target)
        _loop_page_semaphores[loop] = (target, sem)
        return sem
    return entry[1]


def clamp_bbox(bbox: list[float] | list[int], width: int, height: int) -> list[int]:
    """Clamp bounding box coordinates into valid image bounds [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = (round(c) for c in bbox)
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return [x1, y1, x2, y2]


def assemble_markdown(objects: list[ObjectBlock]) -> str:
    """Assemble reading-ordered ObjectBlocks into clean Markdown."""
    parts: list[str] = []
    picture_idx = 0
    for obj in objects:
        block_type = obj.type.strip().lower()
        if block_type == "picture":
            picture_idx += 1
            parts.append(f"![Picture {picture_idx}](picture_{picture_idx}.png)")
            continue
        if not obj.text or not obj.text.strip():
            continue
        text = obj.text.strip()
        if block_type == "title" and not text.startswith("#"):
            text = f"# {text}"
        elif block_type == "section-header" and not text.startswith("#"):
            text = f"## {text}"
        elif block_type == "list-item" and not (
            text.startswith(("-", "*")) or text[0].isdigit()
        ):
            text = f"- {text}"
        parts.append(text)
    return "\n\n".join(parts)


@dataclass(slots=True)
class PageProcessOutput:
    objects: list[ObjectBlock]
    markdown: str
    segmentation_ms: float
    vlm_ms: float
    ocr_block_count: int
    token_usage: TokenUsage


def _encode_crop_png(img: Image.Image, bbox: list[int]) -> bytes:
    crop = pad_to_multiple_of_28(img.crop(tuple(bbox)))
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue()


async def _call_vlm_block(
    vlm: VLMService,
    image_bytes: bytes,
    block_type: str,
    semaphore: asyncio.Semaphore,
) -> VLMResult:
    async with semaphore:
        has_explicit_usage_method = isinstance(vlm, VLMService) or (
            "extract_markdown_with_usage" in getattr(vlm, "__dict__", {})
            or any("extract_markdown_with_usage" in cls.__dict__ for cls in type(vlm).__mro__)
        )
        if has_explicit_usage_method:
            res = vlm.extract_markdown_with_usage(image_bytes, block_type=block_type)
            if asyncio.iscoroutine(res):
                res = await res
            if isinstance(res, VLMResult):
                return res
        # Compatibility fallback for simplified mocks implementing extract_markdown
        maybe_text = vlm.extract_markdown(image_bytes)
        if asyncio.iscoroutine(maybe_text):
            maybe_text = await maybe_text
        return VLMResult(text=str(maybe_text or ""), usage=TokenUsage(), latency_ms=0.0)


async def process_image_page(
    img: Image.Image,
    *,
    bbox_only: bool = False,
    page_number: int | None = None,
    segmentator_fn: Callable[[Image.Image], list[dict[str, Any]]] | None = None,
    vlm_getter: Callable[[], VLMService] | None = None,
    vlm_semaphore: asyncio.Semaphore | None = None,
) -> PageProcessOutput:
    """Run layout segmentation in a worker thread, then OCR text blocks concurrently via VLM."""
    width, height = img.size
    seg_fn = segmentator_fn or run_segmentation

    seg_start = time.perf_counter()
    try:
        detections = await asyncio.to_thread(seg_fn, img)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Layout segmentation failed",
            extra={"error_type": type(exc).__name__, "page": page_number},
        )
        raise HTTPException(
            status_code=502,
            detail="Layout segmentation failed while processing the document.",
        ) from exc
    segmentation_ms = (time.perf_counter() - seg_start) * 1000.0

    # Build initial blocks preserving detection / reading order
    prepared: list[tuple[int, str, list[int], float | None, bool]] = []
    for order_idx, det in enumerate(detections):
        block_type = str(det["type"])
        bbox = clamp_bbox(det["bbox"], width, height)
        confidence = det.get("confidence")
        should_ocr = (not bbox_only) and (block_type.lower() in ALLOWED_OCR_TYPES)
        prepared.append((order_idx, block_type, bbox, confidence, should_ocr))

    vlm_ms = 0.0
    total_usage = TokenUsage()
    ocr_indices = [idx for idx, _, _, _, should_ocr in prepared if should_ocr]
    texts_by_idx: dict[int, str] = {}

    if ocr_indices:
        vlm = (vlm_getter or get_vlm_service)()
        sem = vlm_semaphore or get_vlm_semaphore()

        # Prepare crops outside the VLM wait (fast Pillow operation in worker thread for large pages)
        crop_bytes_map: dict[int, bytes] = {}
        for idx in ocr_indices:
            _, _, bbox, _, _ = prepared[idx]
            crop_bytes_map[idx] = _encode_crop_png(img, bbox)

        vlm_start = time.perf_counter()

        async def _run_one(idx: int) -> tuple[int, VLMResult | Exception]:
            _, block_type, _, _, _ = prepared[idx]
            try:
                res = await _call_vlm_block(vlm, crop_bytes_map[idx], block_type, sem)
                return idx, res
            except Exception as exc:  # noqa: BLE001
                return idx, exc

        results = await asyncio.gather(*(_run_one(idx) for idx in ocr_indices))
        vlm_ms = (time.perf_counter() - vlm_start) * 1000.0

        failures: list[Exception] = []
        for idx, outcome in results:
            if isinstance(outcome, Exception):
                failures.append(outcome)
                _, block_type, _, _, _ = prepared[idx]
                logger.error(
                    "VLM block extraction failed",
                    extra={
                        "block_index": idx,
                        "block_type": block_type,
                        "page": page_number,
                        "error_type": type(outcome).__name__,
                    },
                )
                texts_by_idx[idx] = ""
            else:
                texts_by_idx[idx] = outcome.text
                total_usage.add(outcome.usage)

        if len(failures) == len(ocr_indices):
            raise HTTPException(
                status_code=502,
                detail="VLM OCR service failed for all detected text blocks.",
            )

    objects: list[ObjectBlock] = []
    for order_idx, block_type, bbox, confidence, should_ocr in prepared:
        text: str | None = texts_by_idx[order_idx] if should_ocr else None
        objects.append(
            ObjectBlock(
                type=block_type,
                bbox=bbox,
                confidence=confidence,
                text=text,
                order=order_idx,
                page=page_number,
            )
        )

    markdown = "" if bbox_only else assemble_markdown(objects)
    return PageProcessOutput(
        objects=objects,
        markdown=markdown,
        segmentation_ms=round(segmentation_ms, 2),
        vlm_ms=round(vlm_ms, 2),
        ocr_block_count=len(ocr_indices),
        token_usage=total_usage,
    )
