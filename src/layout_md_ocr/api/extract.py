"""`/api/extract` endpoint: Pydantic-validated structured extraction with bbox grounding."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import time
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel, ValidationError

from layout_md_ocr.api.objects import ALLOWED_EXTENSIONS as IMAGE_EXTENSIONS
from layout_md_ocr.api.objects import _validate_image_upload
from layout_md_ocr.logging_utils import get_request_id
from layout_md_ocr.schemas.extract import (
    PRESET_SCHEMAS,
    ExtractResponse,
    FieldGrounding,
    IndexedBlock,
    build_pydantic_model_from_json_schema,
)
from layout_md_ocr.schemas.response import ProcessingMetadata, TokenUsage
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

logger = logging.getLogger("layout_md_ocr.api.extract")

router = APIRouter()

_NON_ALNUM_RE = re.compile(r"[^\w]+", re.UNICODE)
_DIGITS_ONLY_RE = re.compile(r"\d+")


def _resolve_target_schema(
    preset: str | None, schema_json: str | None
) -> tuple[str | None, type[BaseModel], dict[str, Any]]:
    """Resolve either a built-in preset or a user-supplied JSON Schema into a Pydantic model."""
    if not preset and not schema_json:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide either 'preset' "
                f"({', '.join(sorted(PRESET_SCHEMAS))}) or 'schema_json'."
            ),
        )

    if schema_json:
        try:
            raw_schema = json.loads(schema_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid JSON in 'schema_json': {exc.msg}"
            ) from exc
        try:
            model_cls = build_pydantic_model_from_json_schema(raw_schema)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return None, model_cls, raw_schema

    assert preset is not None
    preset_key = preset.strip().lower()
    if preset_key not in PRESET_SCHEMAS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown preset '{preset}'. Available presets: "
                + ", ".join(sorted(PRESET_SCHEMAS))
            ),
        )
    model_cls = PRESET_SCHEMAS[preset_key]
    return preset_key, model_cls, model_cls.model_json_schema()


def _flatten_leaf_fields(data: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten nested dict/list structures into (field_path, scalar_value) pairs."""
    items: list[tuple[str, Any]] = []
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                items.extend(_flatten_leaf_fields(value, path))
            elif value is not None:
                items.append((path, value))
    elif isinstance(data, list):
        for idx, value in enumerate(data):
            path = f"{prefix}[{idx}]"
            if isinstance(value, (dict, list)):
                items.extend(_flatten_leaf_fields(value, path))
            elif value is not None:
                items.append((path, value))
    elif prefix and data is not None:
        items.append((prefix, data))
    return items


def _union_bboxes(bboxes: list[list[int]]) -> list[int]:
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def _normalize_text(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def _find_best_block_for_value(value: Any, blocks: list[IndexedBlock]) -> IndexedBlock | None:
    """Deterministically ground an extracted scalar value to the best matching OCR block."""
    raw_str = str(value).strip()
    if not raw_str:
        return None

    # Handle integer-valued floats like 1500000.0 cleanly
    candidates = [raw_str]
    if isinstance(value, float) and value.is_integer():
        candidates.append(str(int(value)))

    norm_candidates = [_normalize_text(c) for c in candidates if _normalize_text(c)]
    digit_candidates = ["".join(_DIGITS_ONLY_RE.findall(c)) for c in candidates]
    digit_candidates = [d for d in digit_candidates if len(d) >= 3]

    best_block: IndexedBlock | None = None
    best_score = 0.0

    for blk in blocks:
        if not blk.text:
            continue
        blk_text = blk.text
        blk_norm = _normalize_text(blk_text)
        blk_digits = "".join(_DIGITS_ONLY_RE.findall(blk_text))

        score = 0.0
        for cand in candidates:
            if cand.lower() in blk_text.lower():
                score = max(score, 1.0)
        for nc in norm_candidates:
            if nc and nc in blk_norm:
                score = max(score, 0.9)
        if score < 0.8 and digit_candidates and blk_digits:
            for dc in digit_candidates:
                if dc in blk_digits:
                    score = max(score, 0.8)
        if score == 0.0 and norm_candidates:
            # Token overlap fallback for longer strings
            val_tokens = set(norm_candidates[0].split())
            blk_tokens = set(blk_norm.split())
            if val_tokens and blk_tokens:
                overlap = len(val_tokens & blk_tokens) / len(val_tokens)
                if overlap >= 0.6:
                    score = 0.6 * overlap

        if score > best_score:
            best_score = score
            best_block = blk

    return best_block


def ground_extracted_fields(
    validated_data: dict[str, Any],
    field_sources: dict[str, Any],
    blocks: list[IndexedBlock],
) -> list[FieldGrounding]:
    """Attach verified source bounding boxes to every extracted field."""
    blocks_by_id = {blk.block_id: blk for blk in blocks}
    groundings: list[FieldGrounding] = []

    for field_path, value in _flatten_leaf_fields(validated_data):
        raw_refs = field_sources.get(field_path)
        if isinstance(raw_refs, str):
            ref_ids = [raw_refs]
        elif isinstance(raw_refs, list):
            ref_ids = [str(r) for r in raw_refs]
        else:
            ref_ids = []

        matched_blocks = [blocks_by_id[rid] for rid in ref_ids if rid in blocks_by_id]
        if matched_blocks:
            primary_page = matched_blocks[0].page
            same_page_blocks = [b for b in matched_blocks if b.page == primary_page]
            bbox = _union_bboxes([b.bbox for b in same_page_blocks])
            snippet = " ".join((b.text or "").strip() for b in same_page_blocks).strip()
            groundings.append(
                FieldGrounding(
                    field_path=field_path,
                    value=value,
                    bbox=bbox,
                    page=primary_page,
                    block_id=same_page_blocks[0].block_id,
                    source_text=snippet[:200] if snippet else None,
                    match_method="vlm_block_ref",
                )
            )
            continue

        fallback_blk = _find_best_block_for_value(value, blocks)
        if fallback_blk is not None:
            snippet = (fallback_blk.text or "").strip()
            groundings.append(
                FieldGrounding(
                    field_path=field_path,
                    value=value,
                    bbox=list(fallback_blk.bbox),
                    page=fallback_blk.page,
                    block_id=fallback_blk.block_id,
                    source_text=snippet[:200] if snippet else None,
                    match_method="text_grounding",
                )
            )
        else:
            groundings.append(
                FieldGrounding(
                    field_path=field_path,
                    value=value,
                    bbox=None,
                    page=None,
                    block_id=None,
                    source_text=None,
                    match_method="unmatched",
                )
            )

    return groundings


def _build_extraction_prompt(
    blocks: list[IndexedBlock],
    target_schema: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    block_lines: list[str] = []
    for blk in blocks:
        text_preview = (blk.text or "").replace("\n", " ").strip()
        block_lines.append(
            f"[{blk.block_id}] page={blk.page or 1} type={blk.type} "
            f"bbox={blk.bbox}: {text_preview}"
        )

    blocks_context = "\n".join(block_lines) if block_lines else "(no text blocks detected)"
    envelope_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "data": target_schema,
            "field_sources": {
                "type": "object",
                "description": (
                    "Map each extracted leaf field path (e.g. 'invoice_number', "
                    "'line_items[0].amount') to a list of supporting block IDs (e.g. ['B2'])."
                ),
                "additionalProperties": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        },
        "required": ["data", "field_sources"],
        "additionalProperties": False,
    }

    prompt = (
        "Extract structured data from the document OCR blocks below.\n"
        "Rules:\n"
        "1. Populate `data` strictly following the target JSON schema. Use null for missing fields.\n"
        "2. For numeric currency/amount fields, output plain JSON numbers without currency symbols "
        "or thousand separators (e.g. 1500000 instead of '1.500.000 VND').\n"
        "3. In `field_sources`, map every extracted field path (such as 'invoice_number' or "
        "'line_items[0].description') to the exact list of block IDs (e.g. ['B3']) containing that "
        "value.\n"
        "4. Return ONLY valid JSON matching the envelope schema.\n\n"
        f"Target JSON Schema for `data`:\n{json.dumps(target_schema, ensure_ascii=False)}\n\n"
        f"Document OCR Blocks:\n{blocks_context}\n"
    )
    return prompt, envelope_schema


def _encode_image_for_vlm(img: Image.Image, max_side: int = 1600) -> bytes:
    resized = img.copy()
    resized.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


@router.post("/api/extract", response_model=ExtractResponse)
async def extract_structured_data(
    file: Annotated[UploadFile, File(...)],
    preset: Annotated[
        str | None,
        Form(description="Preset schema name: invoice, receipt, form, or id_document"),
    ] = None,
    custom_schema: Annotated[
        str | None,
        Form(
            alias="schema_json",
            description="Custom JSON Schema string describing the desired output object",
        ),
    ] = None,
    dpi: Annotated[
        int | None,
        Query(ge=72, le=300, description="Rendering DPI when uploading a PDF"),
    ] = None,
    pages: Annotated[
        str | None,
        Query(description="Optional 1-based page selection when uploading a PDF"),
    ] = None,
) -> ExtractResponse:
    total_start = time.perf_counter()
    resolved_preset, target_model, target_schema = _resolve_target_schema(preset, custom_schema)

    filename = file.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    payload = await file.read()

    render_ms: float | None = None
    rendered_pages: list[tuple[int, Image.Image]]

    if ext == "pdf":
        validate_pdf_bytes(filename, payload)
        render_start = time.perf_counter()
        total_pdf_pages = await asyncio.to_thread(get_pdf_page_count, payload)
        if total_pdf_pages <= 0:
            raise HTTPException(status_code=400, detail="PDF document contains no pages.")
        selected_pages = parse_page_selection(pages, total_pdf_pages)
        if len(selected_pages) > settings.max_pdf_pages:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"PDF exceeds maximum page limit ({len(selected_pages)} > "
                    f"{settings.max_pdf_pages} pages)."
                ),
            )
        rendered_pages = await asyncio.to_thread(
            render_pdf_pages, payload, selected_pages, dpi or settings.pdf_dpi
        )
        render_ms = round((time.perf_counter() - render_start) * 1000.0, 2)
    elif ext in IMAGE_EXTENSIONS:
        img = _validate_image_upload(filename, payload)
        rendered_pages = [(1, img)]
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload an image (png/jpg/webp/...) or a PDF file.",
        )

    page_sem = get_page_semaphore()
    vlm_sem = get_vlm_semaphore()

    async def _ocr_page(page_num: int, page_img: Image.Image):
        async with page_sem:
            return page_num, await process_image_page(
                page_img,
                bbox_only=False,
                page_number=page_num,
                segmentator_fn=run_segmentation,
                vlm_getter=get_vlm_service,
                vlm_semaphore=vlm_sem,
            )

    ocr_results = await asyncio.gather(
        *(_ocr_page(page_num, page_img) for page_num, page_img in rendered_pages)
    )
    ocr_results.sort(key=lambda item: item[0])

    indexed_blocks: list[IndexedBlock] = []
    total_seg_ms = 0.0
    total_vlm_ms = 0.0
    total_ocr_blocks = 0
    total_usage = TokenUsage()
    block_counter = 0

    for page_num, page_out in ocr_results:
        total_seg_ms += page_out.segmentation_ms
        total_vlm_ms += page_out.vlm_ms
        total_ocr_blocks += page_out.ocr_block_count
        total_usage.add(page_out.token_usage)
        for obj in page_out.objects:
            indexed_blocks.append(
                IndexedBlock(
                    block_id=f"B{block_counter}",
                    type=obj.type,
                    bbox=obj.bbox,
                    confidence=obj.confidence,
                    text=obj.text,
                    order=obj.order,
                    page=page_num,
                )
            )
            block_counter += 1

    extraction_prompt, envelope_schema = _build_extraction_prompt(indexed_blocks, target_schema)
    vlm = get_vlm_service()
    context_images = (
        [_encode_image_for_vlm(rendered_pages[0][1])] if len(rendered_pages) == 1 else None
    )

    extract_start = time.perf_counter()
    try:
        async with vlm_sem:
            vlm_res = await vlm.extract_structured_json(
                prompt=extraction_prompt,
                json_schema=envelope_schema,
                images=context_images,
                schema_name=f"extract_{resolved_preset or 'custom'}",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Structured extraction VLM call failed",
            extra={"error_type": type(exc).__name__, "preset": resolved_preset},
        )
        raise HTTPException(
            status_code=502,
            detail="Structured extraction failed while querying VLM service.",
        ) from exc

    total_vlm_ms += (time.perf_counter() - extract_start) * 1000.0
    total_usage.add(vlm_res.usage)

    raw_payload = vlm_res.data
    if isinstance(raw_payload, dict) and "data" in raw_payload and isinstance(
        raw_payload["data"], dict
    ):
        raw_data = raw_payload["data"]
        raw_sources = raw_payload.get("field_sources") or {}
    else:
        # Fallback if VLM returned the target object directly without envelope
        raw_data = raw_payload
        raw_sources = {}

    if not isinstance(raw_sources, dict):
        raw_sources = {}

    try:
        validated_model = target_model.model_validate(raw_data)
    except ValidationError as exc:
        logger.warning(
            "Extracted JSON failed Pydantic schema validation",
            extra={"preset": resolved_preset, "error_count": len(exc.errors())},
        )
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Extracted data failed schema validation.",
                "errors": exc.errors(),
            },
        ) from exc

    validated_data = validated_model.model_dump()
    field_groundings = ground_extracted_fields(validated_data, raw_sources, indexed_blocks)

    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    request_id = get_request_id()
    metadata = ProcessingMetadata(
        request_id=request_id,
        render_ms=render_ms,
        segmentation_ms=round(total_seg_ms, 2),
        vlm_ms=round(total_vlm_ms, 2),
        total_ms=total_ms,
        block_count=len(indexed_blocks),
        ocr_block_count=total_ocr_blocks,
        page_count=len(rendered_pages),
        token_usage=total_usage,
    )

    logger.info(
        "Completed /api/extract request",
        extra={
            "endpoint": "/api/extract",
            "preset": resolved_preset,
            "page_count": metadata.page_count,
            "segmentation_ms": metadata.segmentation_ms,
            "vlm_ms": metadata.vlm_ms,
            "total_ms": metadata.total_ms,
            "block_count": metadata.block_count,
            "grounded_fields": sum(1 for f in field_groundings if f.bbox is not None),
            "total_fields": len(field_groundings),
            "token_usage": metadata.token_usage.model_dump(),
        },
    )

    return ExtractResponse(
        preset=resolved_preset,
        data=validated_data,
        fields=field_groundings,
        validation_status="valid",
        blocks=indexed_blocks,
        metadata=metadata,
    )
