"""Response models for layout OCR, PDF processing, and health endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


class ProcessingMetadata(BaseModel):
    request_id: str | None = Field(default=None, description="Correlation ID for this request")
    render_ms: float | None = Field(default=None, description="PDF rendering time in ms")
    segmentation_ms: float = Field(default=0.0, description="Layout segmentation time in ms")
    vlm_ms: float = Field(default=0.0, description="VLM OCR / extraction wall time in ms")
    total_ms: float = Field(default=0.0, description="End-to-end request processing time in ms")
    block_count: int = Field(default=0, ge=0, description="Total detected layout blocks")
    ocr_block_count: int = Field(default=0, ge=0, description="Blocks sent to VLM OCR")
    page_count: int | None = Field(default=None, ge=1, description="Number of pages processed")
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class ObjectBlock(BaseModel):
    type: str = Field(..., description="Document element type (e.g., Text, Table, Picture)")
    bbox: list[int] = Field(..., description="Bounding box coordinates [x1, y1, x2, y2]")
    confidence: float | None = Field(None, description="Detection confidence score in [0, 1]")
    text: str | None = Field(None, description="Extracted Markdown content for the region")
    order: int | None = Field(None, description="0-based reading order index on the page")
    page: int | None = Field(None, description="1-based page number (for multi-page documents)")


class ObjectsResponse(BaseModel):
    objects: list[ObjectBlock]
    markdown: str | None = Field(
        default=None, description="Assembled Markdown content in reading order"
    )
    metadata: ProcessingMetadata | None = Field(
        default=None, description="Timings, block counts, and token usage metadata"
    )


class MarkdownResponse(BaseModel):
    markdown: str = Field(..., description="Extracted Markdown content from the image crop")


class PageResult(BaseModel):
    page_number: int = Field(..., ge=1, description="1-based page number")
    width: int = Field(..., ge=1, description="Rendered page width in pixels")
    height: int = Field(..., ge=1, description="Rendered page height in pixels")
    objects: list[ObjectBlock] = Field(default_factory=list)
    markdown: str = Field(default="", description="Page Markdown assembled in reading order")


class PDFResponse(BaseModel):
    page_count: int = Field(..., ge=1)
    pages: list[PageResult]
    markdown: str = Field(..., description="Complete merged Markdown across all pages")
    metadata: ProcessingMetadata


class HealthResponse(BaseModel):
    status: str = Field(..., description="Liveness status ('ok')")
    version: str = Field(..., description="Service version")


class ReadyResponse(BaseModel):
    status: str = Field(..., description="Readiness status ('ready' or 'not_ready')")
    version: str = Field(..., description="Service version")
    segmentator_loaded: bool = Field(..., description="Whether YOLO segmentator weights are loaded")
    vlm_configured: bool = Field(..., description="Whether VLM base URL & model are configured")
    detail: str | None = Field(default=None, description="Optional diagnostic reason if not ready")
