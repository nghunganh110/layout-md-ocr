"""Stateless async VLM service built on OpenAI-compatible AsyncOpenAI."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from layout_md_ocr.schemas.response import MarkdownResponse, TokenUsage
from layout_md_ocr.settings import Settings, settings

logger = logging.getLogger("layout_md_ocr.vlm")

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n```$")
_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")

MARKDOWN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "markdown": {
            "type": "string",
            "description": "Extracted Markdown content for the image crop",
        }
    },
    "required": ["markdown"],
    "additionalProperties": False,
}

SYSTEM_OCR_PROMPT = (
    "You are a high-precision document OCR engine. "
    "Transcribe content faithfully without hallucinating, translating, or summarizing. "
    "Preserve exact numbers, currency symbols, punctuation, and Unicode/Vietnamese diacritics. "
    "Always return valid JSON matching the requested schema."
)

TABLE_PROMPT = """\
Extract the table in this image crop accurately.
Rules:
1. Preserve EVERY column and EVERY row without dropping, merging, or reordering cells.
2. Keep header rows, numbers, units, and empty cells aligned in the exact column structure.
3. Use clean GitHub-Flavored Markdown table syntax (`| col1 | col2 |` with separator `| --- | --- |`).
4. If the table contains merged cells (rowspan or colspan) that cannot be represented faithfully in Markdown, output valid HTML `<table>` markup instead.
5. Return ONLY JSON: {"markdown": "<table_markdown_or_html>"}. If unreadable/empty, return {"markdown": ""}.
"""

FORMULA_PROMPT = """\
Extract the mathematical formula or equation in this image crop as exact LaTeX.
Rules:
1. Preserve all symbols, Greek letters, fractions, matrices, limits, integrals, subscripts, and superscripts exactly.
2. Wrap display/standalone equations in `$$ ... $$` and inline expressions in `$ ... $`.
3. Do NOT explain or simplify the formula.
4. Return ONLY JSON: {"markdown": "<latex_formula>"}. If unreadable/empty, return {"markdown": ""}.
"""

HEADER_PROMPT = """\
Extract the heading or title text in this image crop as clean Markdown.
Rules:
1. Preserve the exact wording, numbering, and capitalization (including Unicode/Vietnamese diacritics).
2. Format major titles with `# ` and section headers with `## ` (only if not already prefixed).
3. Return ONLY JSON: {"markdown": "<heading_markdown>"}. If unreadable/empty, return {"markdown": ""}.
"""

LIST_ITEM_PROMPT = """\
Extract the list item(s) in this image crop as clean Markdown.
Rules:
1. Preserve exact bullet markers (`- `) or ordered numbering (`1.`, `a)`, etc.) and sub-item indentation.
2. Keep all text, punctuation, and numbers verbatim.
3. Return ONLY JSON: {"markdown": "<list_markdown>"}. If unreadable/empty, return {"markdown": ""}.
"""

TEXT_PROMPT = """\
Extract all readable text in this image crop as clean Markdown.
Rules:
1. Preserve paragraph structure, line breaks where meaningful, emphasis (bold/italic), numbers, and Unicode/Vietnamese diacritics verbatim.
2. Do NOT add explanations, commentary, or surrounding code fences.
3. Return ONLY JSON: {"markdown": "<text_markdown>"}. If the crop contains no readable text, return {"markdown": ""}.
"""

_BLOCK_PROMPT_MAP: dict[str, str] = {
    "table": TABLE_PROMPT,
    "formula": FORMULA_PROMPT,
    "title": HEADER_PROMPT,
    "section-header": HEADER_PROMPT,
    "page-header": HEADER_PROMPT,
    "list-item": LIST_ITEM_PROMPT,
    "text": TEXT_PROMPT,
    "caption": TEXT_PROMPT,
    "footnote": TEXT_PROMPT,
    "page-footer": TEXT_PROMPT,
}


def get_prompt_for_block_type(block_type: str | None) -> str:
    """Return the specialized OCR prompt tailored to the detected DocLayNet block type."""
    if not block_type:
        return TEXT_PROMPT
    return _BLOCK_PROMPT_MAP.get(block_type.strip().lower(), TEXT_PROMPT)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _parse_json_payload(raw_content: str) -> dict[str, Any]:
    """Parse JSON from a VLM response, gracefully stripping markdown code fences if present."""
    cleaned = _strip_code_fence(raw_content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT_RE.search(cleaned)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("VLM response did not contain a valid JSON object")


def _extract_usage(response: Any) -> TokenUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0
    )
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException))


def _is_response_format_unsupported(exc: Exception) -> bool:
    if isinstance(exc, APIStatusError) and exc.status_code in (400, 422):
        msg = str(exc).lower()
        return any(
            token in msg
            for token in ("response_format", "json_schema", "structured", "unsupported", "grammar")
        )
    return False


@dataclass(slots=True)
class VLMResult:
    text: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0


@dataclass(slots=True)
class StructuredVLMResult:
    data: dict[str, Any]
    raw_text: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0


class VLMServiceError(RuntimeError):
    """Raised when VLM inference fails after retries or returns an invalid payload."""


class VLMService:
    """Stateless AsyncOpenAI-backed VLM service with retry, timeout, and structured JSON output."""

    def __init__(
        self,
        cfg: Settings | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = cfg or settings
        self.api_key = self.settings.openai_api_key or "not-set"
        self.base_url = self.settings.openai_base_url
        self.model = self.settings.openai_api_model
        self.proxy = self.settings.openai_proxy
        self.timeout = self.settings.vlm_timeout_seconds
        self.max_retries = self.settings.vlm_max_retries
        self.retry_base_delay = self.settings.vlm_retry_base_delay
        self.retry_max_delay = self.settings.vlm_retry_max_delay
        self.temperature = self.settings.vlm_temperature
        self.max_tokens = self.settings.vlm_max_tokens

        self._http_client: httpx.AsyncClient | None = None
        if client is not None:
            self._client = client
        else:
            http_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(self.timeout)}
            if self.proxy:
                http_kwargs["proxy"] = self.proxy
            self._http_client = httpx.AsyncClient(**http_kwargs)
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=0,  # Explicit exponential backoff is managed below
                http_client=self._http_client,
            )

    async def aclose(self) -> None:
        """Close underlying async HTTP/OpenAI clients cleanly."""
        try:
            await self._client.close()
        finally:
            if self._http_client is not None and not self._http_client.is_closed:
                await self._http_client.aclose()

    def _compute_backoff(self, attempt: int) -> float:
        base = min(self.retry_max_delay, self.retry_base_delay * (2**attempt))
        return base * random.uniform(0.75, 1.25)

    async def _chat_completion_with_retry(
        self,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any:
        """Execute a stateless chat completion call with exponential backoff on 429/5xx/timeouts."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "timeout": self.timeout,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_exception(exc) or attempt >= self.max_retries:
                    raise
                delay = self._compute_backoff(attempt)
                logger.warning(
                    "Transient VLM error; retrying",
                    extra={
                        "attempt": attempt + 1,
                        "max_retries": self.max_retries,
                        "retry_delay_s": round(delay, 3),
                        "error_type": type(exc).__name__,
                    },
                )
                await asyncio.sleep(delay)

        raise VLMServiceError(f"VLM call failed after retries: {last_exc}") from last_exc

    async def _call_structured_json(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any],
        schema_name: str,
    ) -> tuple[str, TokenUsage, float]:
        """Call chat completions using json_schema with graceful fallback to json_object / text."""
        start = time.perf_counter()
        formats_to_try: list[dict[str, Any] | None] = [
            {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            },
            {"type": "json_object"},
            None,
        ]

        last_exc: Exception | None = None
        for idx, fmt in enumerate(formats_to_try):
            try:
                response = await self._chat_completion_with_retry(
                    messages=messages,
                    response_format=fmt,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                content = ""
                if response.choices and response.choices[0].message:
                    content = response.choices[0].message.content or ""
                return content, _extract_usage(response), elapsed_ms
            except Exception as exc:
                last_exc = exc
                if idx < len(formats_to_try) - 1 and _is_response_format_unsupported(exc):
                    logger.info(
                        "VLM backend rejected response_format; falling back",
                        extra={"failed_format": fmt["type"] if fmt else "none"},
                    )
                    continue
                raise

        raise VLMServiceError(f"Structured VLM call failed: {last_exc}") from last_exc

    @staticmethod
    def _build_image_content(
        prompt: str, images: list[bytes] | None = None
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if images:
            for img_bytes in images:
                b64 = base64.b64encode(img_bytes).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
        return content

    async def extract_markdown_with_usage(
        self,
        image_bytes: bytes,
        block_type: str | None = None,
        prompt: str | None = None,
    ) -> VLMResult:
        """Extract Markdown from a single cropped image region with block-aware prompting."""
        effective_prompt = prompt or get_prompt_for_block_type(block_type)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_OCR_PROMPT},
            {
                "role": "user",
                "content": self._build_image_content(effective_prompt, [image_bytes]),
            },
        ]

        raw_content, usage, latency_ms = await self._call_structured_json(
            messages=messages,
            json_schema=MARKDOWN_JSON_SCHEMA,
            schema_name="markdown_response",
        )

        if not raw_content or not raw_content.strip():
            logger.warning("VLM returned empty content for block", extra={"block_type": block_type})
            return VLMResult(text="", usage=usage, latency_ms=latency_ms)

        try:
            payload = _parse_json_payload(raw_content)
            parsed = MarkdownResponse.model_validate(payload)
            return VLMResult(
                text=_strip_code_fence(parsed.markdown),
                usage=usage,
                latency_ms=latency_ms,
            )
        except Exception:  # noqa: BLE001
            # Graceful fallback if a model returned raw markdown despite json_object prompt
            logger.warning(
                "VLM response was not strict JSON; using raw cleaned text fallback",
                extra={"block_type": block_type},
            )
            return VLMResult(
                text=_strip_code_fence(raw_content),
                usage=usage,
                latency_ms=latency_ms,
            )

    async def extract_markdown(
        self,
        image_bytes: bytes,
        block_type: str | None = None,
        prompt: str | None = None,
    ) -> str:
        """Convenience wrapper returning only the extracted Markdown string."""
        result = await self.extract_markdown_with_usage(
            image_bytes=image_bytes,
            block_type=block_type,
            prompt=prompt,
        )
        return result.text

    async def extract_structured_json(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        images: list[bytes] | None = None,
        schema_name: str = "structured_extraction",
        system_prompt: str | None = None,
    ) -> StructuredVLMResult:
        """Run stateless structured JSON extraction against the VLM."""
        sys_msg = system_prompt or (
            "You are a precision document information extraction engine. "
            "Extract only facts grounded in the provided document blocks/images. "
            "Return valid JSON strictly conforming to the requested schema."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": self._build_image_content(prompt, images),
            },
        ]

        raw_content, usage, latency_ms = await self._call_structured_json(
            messages=messages,
            json_schema=json_schema,
            schema_name=schema_name,
        )
        if not raw_content or not raw_content.strip():
            raise VLMServiceError("VLM returned empty structured extraction response")

        try:
            parsed = _parse_json_payload(raw_content)
        except Exception as exc:
            raise VLMServiceError(f"Failed to parse JSON from VLM extraction: {exc}") from exc

        return StructuredVLMResult(
            data=parsed,
            raw_text=raw_content,
            usage=usage,
            latency_ms=latency_ms,
        )
