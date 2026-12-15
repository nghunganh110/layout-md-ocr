"""`/api/pdf` endpoint: multi-page PDF rendering, concurrent page + block OCR, merged Markdown."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image

from layout_md_ocr.logging_utils import get_request_id
from layout_md_ocr.schemas.response import (
    PageResult,
    PDFResponse,
    ProcessingMetadata,
    TokenUsage,
)
from layout_md_ocr.services.pipeline import (
    get_page_semaphore,
    get_vlm_semaphore,
    get_vlm_service,
    process_image_page,
)
from layout_md_ocr.services.segmentator import run_segmentation
from layout_md_ocr.settings import settings
from layout_md_ocr.utils.pdf import (
    get_pdf_page_count,
    parse_page_selection,
    render_pdf_pages,
    validate_pdf_bytes,
)

logger = logging.getLogger("layout_md_ocr.api.pdf")

router = APIRouter()


def _merge_page_markdowns(pages: list[PageResult]) -> str:
    sections: list[str] = []
    for page in pages:
        content = page.markdown.strip()
        if not content:
            continue
        if len(pages) > 1:
            sections.append(f"<!-- Page {page.page_number} -->\n\n{content}")
        else:
            sections.append(content)
    return "\n\n---\n\n".join(sections)


@router.post("/api/pdf", response_model=PDFResponse)
async def predict_pdf(
    file: Annotated[UploadFile, File(...)],
    bbox_only: Annotated[
        bool,
        Query(description="If true, return layout bounding boxes only without calling VLM"),
    ] = False,
    dpi: Annotated[
        int | None,
        Query(ge=72, le=300, description="PDF rendering DPI (72-300)"),
    ] = None,
    pages: Annotated[
        str | None,
        Query(description="Optional 1-based page selection, e.g. '1-3' or '1,3,5'"),
    ] = None,
) -> PDFResponse:
    total_start = time.perf_counter()
    filename = file.filename or ""
    pdf_bytes = await file.read()
    validate_pdf_bytes(filename, pdf_bytes)

    render_start = time.perf_counter()
    total_pdf_pages = await asyncio.to_thread(get_pdf_page_count, pdf_bytes)
    if total_pdf_pages <= 0:
        raise HTTPException(status_code=400, detail="PDF document contains no pages.")

    selected_pages = parse_page_selection(pages, total_pdf_pages)
    if len(selected_pages) > settings.max_pdf_pages:
        raise HTTPException(
            status_code=400,
            detail=(
                f"PDF exceeds maximum page limit ({len(selected_pages)} > "
                f"{settings.max_pdf_pages} pages). Use the 'pages' query parameter to slice."
            ),
        )

    effective_dpi = dpi or settings.pdf_dpi
    rendered_pages: list[tuple[int, Image.Image]] = await asyncio.to_thread(
        render_pdf_pages, pdf_bytes, selected_pages, effective_dpi
    )
    render_ms = round((time.perf_counter() - render_start) * 1000.0, 2)

    if not rendered_pages:
        raise HTTPException(status_code=400, detail="Failed to render any pages from PDF.")

    request_id = get_request_id()
    logger.info(
        "Processing PDF upload",
        extra={
            "endpoint": "/api/pdf",
            "page_count": len(rendered_pages),
            "dpi": effective_dpi,
            "file_bytes": len(pdf_bytes),
            "bbox_only": bbox_only,
        },
    )

    page_sem = get_page_semaphore()
    vlm_sem = get_vlm_semaphore()

    async def _process_one_page(
        page_num: int, img: Image.Image
    ) -> tuple[PageResult, float, float, int, TokenUsage]:
        async with page_sem:
            page_out = await process_image_page(
                img,
                bbox_only=bbox_only,
                page_number=page_num,
                segmentator_fn=run_segmentation,
                vlm_getter=get_vlm_service,
                vlm_semaphore=vlm_sem,
            )
            width, height = img.size
            page_result = PageResult(
                page_number=page_num,
                width=width,
                height=height,
                objects=page_out.objects,
                markdown=page_out.markdown,
            )
            return (
                page_result,
                page_out.segmentation_ms,
                page_out.vlm_ms,
                page_out.ocr_block_count,
                page_out.token_usage,
            )

    processed = await asyncio.gather(
        *(_process_one_page(page_num, img) for page_num, img in rendered_pages)
    )
    processed.sort(key=lambda item: item[0].page_number)

    page_results: list[PageResult] = []
    total_seg_ms = 0.0
    total_vlm_ms = 0.0
    total_blocks = 0
    total_ocr_blocks = 0
    total_usage = TokenUsage()

    for page_res, seg_ms, vlm_ms, ocr_cnt, usage in processed:
        page_results.append(page_res)
        total_seg_ms += seg_ms
        total_vlm_ms += vlm_ms
        total_blocks += len(page_res.objects)
        total_ocr_blocks += ocr_cnt
        total_usage.add(usage)

    merged_markdown = "" if bbox_only else _merge_page_markdowns(page_results)
    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

    metadata = ProcessingMetadata(
        request_id=request_id,
        render_ms=render_ms,
        segmentation_ms=round(total_seg_ms, 2),
        vlm_ms=round(total_vlm_ms, 2),
        total_ms=total_ms,
        block_count=total_blocks,
        ocr_block_count=total_ocr_blocks,
        page_count=len(page_results),
        token_usage=total_usage,
    )

    logger.info(
        "Completed /api/pdf request",
        extra={
            "endpoint": "/api/pdf",
            "page_count": metadata.page_count,
            "render_ms": metadata.render_ms,
            "segmentation_ms": metadata.segmentation_ms,
            "vlm_ms": metadata.vlm_ms,
            "total_ms": metadata.total_ms,
            "block_count": metadata.block_count,
            "ocr_block_count": metadata.ocr_block_count,
            "token_usage": metadata.token_usage.model_dump(),
        },
    )

    return PDFResponse(
        page_count=len(page_results),
        pages=page_results,
        markdown=merged_markdown,
        metadata=metadata,
    )
