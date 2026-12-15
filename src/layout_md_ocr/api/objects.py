"""`/api/objects` endpoint: layout segmentation followed by concurrent per-block VLM OCR."""

from __future__ import annotations

import io
import logging
import time
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image

from layout_md_ocr.logging_utils import get_request_id
from layout_md_ocr.schemas.response import ObjectsResponse, ProcessingMetadata
from layout_md_ocr.services.pipeline import (
    ALLOWED_OCR_TYPES,
    clamp_bbox,
    get_vlm_service,
    process_image_page,
)
from layout_md_ocr.services.segmentator import run_segmentation
from layout_md_ocr.settings import settings

logger = logging.getLogger("layout_md_ocr.api.objects")

router = APIRouter()

ALLOWED_TYPES = set(ALLOWED_OCR_TYPES)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "webp", "bmp", "tif", "tiff"}

# Backwards-compatible alias
_clamp_bbox = clamp_bbox


def _validate_image_upload(filename: str, payload: bytes) -> Image.Image:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                "File type not allowed. Supported image extensions: "
                + ", ".join(sorted(ALLOWED_EXTENSIONS))
            ),
        )

    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = settings.max_image_size_mb * 1024 * 1024
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed image size is {settings.max_image_size_mb} MB.",
        )

    try:
        with Image.open(io.BytesIO(payload)) as opened:
            return opened.convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file.",
        ) from exc


@router.post("/api/objects", response_model=ObjectsResponse)
async def predict_objects(
    file: Annotated[UploadFile, File(...)],
    bbox_only: Annotated[
        bool,
        Query(description="If true, only return bounding boxes without calling VLM"),
    ] = False,
) -> ObjectsResponse:
    total_start = time.perf_counter()
    filename = file.filename or ""
    image_bytes = await file.read()
    img = _validate_image_upload(filename, image_bytes)

    width, height = img.size
    request_id = get_request_id()
    logger.info(
        "Processing image upload",
        extra={
            "endpoint": "/api/objects",
            "image_width": width,
            "image_height": height,
            "file_bytes": len(image_bytes),
            "bbox_only": bbox_only,
        },
    )

    page_out = await process_image_page(
        img,
        bbox_only=bbox_only,
        segmentator_fn=run_segmentation,
        vlm_getter=get_vlm_service,
    )

    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    metadata = ProcessingMetadata(
        request_id=request_id,
        segmentation_ms=page_out.segmentation_ms,
        vlm_ms=page_out.vlm_ms,
        total_ms=total_ms,
        block_count=len(page_out.objects),
        ocr_block_count=page_out.ocr_block_count,
        page_count=1,
        token_usage=page_out.token_usage,
    )

    logger.info(
        "Completed /api/objects request",
        extra={
            "endpoint": "/api/objects",
            "segmentation_ms": metadata.segmentation_ms,
            "vlm_ms": metadata.vlm_ms,
            "total_ms": metadata.total_ms,
            "block_count": metadata.block_count,
            "ocr_block_count": metadata.ocr_block_count,
            "token_usage": metadata.token_usage.model_dump(),
        },
    )

    return ObjectsResponse(
        objects=page_out.objects,
        markdown=page_out.markdown if not bbox_only else None,
        metadata=metadata,
    )
