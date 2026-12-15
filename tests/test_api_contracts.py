"""Comprehensive API contract, concurrency, error-handling, PDF, extract & logging tests."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import tracemalloc
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from layout_md_ocr.logging_utils import JSONLogFormatter
from layout_md_ocr.main import app
from layout_md_ocr.schemas.response import TokenUsage
from layout_md_ocr.services import segmentator as seg_mod
from layout_md_ocr.services.vlm import StructuredVLMResult, VLMResult
from layout_md_ocr.settings import settings


def _png_bytes(width: int = 200, height: int = 160, color: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _pdf_bytes(num_pages: int = 2, width: int = 200, height: int = 260) -> bytes:
    pages = [
        Image.new("RGB", (width, height), (250 - i * 10, 250, 250))
        for i in range(num_pages)
    ]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()


class _FakeAsyncVLM:
    def __init__(self, delay_s: float = 0.0, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.calls: list[str | None] = []
        self.active = 0
        self.max_active = 0

    async def extract_markdown_with_usage(
        self, image_bytes: bytes, block_type: str | None = None, prompt: str | None = None
    ) -> VLMResult:
        self.calls.append(block_type)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            if self.fail:
                raise RuntimeError("Simulated VLM upstream outage")
            return VLMResult(
                text=f"OCR({block_type}:{len(image_bytes)})",
                usage=TokenUsage(prompt_tokens=50, completion_tokens=15, total_tokens=65),
                latency_ms=self.delay_s * 1000.0,
            )
        finally:
            self.active -= 1


def test_ready_endpoint_reflects_segmentator_loaded_state() -> None:
    client = TestClient(app)
    seg_mod.reset_segmentator_state()
    resp_not_ready = client.get("/ready")
    assert resp_not_ready.status_code == 503
    body = resp_not_ready.json()
    assert body["status"] == "not_ready"
    assert body["segmentator_loaded"] is False

    with patch.object(seg_mod, "_model_instance", object()):
        resp_ready = client.get("/ready")
        assert resp_ready.status_code == 200
        ready_body = resp_ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["segmentator_loaded"] is True


def test_objects_error_handling_400_413_502_and_no_traceback_leak() -> None:
    client = TestClient(app)

    # 400: corrupt image bytes (must NOT be overwritten to 502)
    resp_corrupt = client.post(
        "/api/objects",
        files={"file": ("broken.png", b"not-a-valid-png", "image/png")},
    )
    assert resp_corrupt.status_code == 400
    assert "Traceback" not in resp_corrupt.text

    # 400: empty file
    resp_empty = client.post(
        "/api/objects",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp_empty.status_code == 400

    # 413: file exceeds max_image_size_mb
    with patch.object(settings, "max_image_size_mb", 0):
        resp_large = client.post(
            "/api/objects",
            files={"file": ("big.png", _png_bytes(), "image/png")},
        )
    assert resp_large.status_code == 413
    assert "File too large" in resp_large.json()["detail"]

    # 502: segmentation fails -> safe message, NO raw traceback
    with patch(
        "layout_md_ocr.api.objects.run_segmentation",
        side_effect=RuntimeError("CUDA OOM internal secret path /root/weights.pt"),
    ):
        resp_seg_fail = client.post(
            "/api/objects",
            files={"file": ("page.png", _png_bytes(), "image/png")},
        )
    assert resp_seg_fail.status_code == 502
    assert "Traceback" not in resp_seg_fail.text
    assert "/root/weights.pt" not in resp_seg_fail.text

    # 502: VLM fails for all blocks
    fake_dets = [{"type": "Text", "bbox": [10, 10, 100, 50], "confidence": 0.9}]
    with (
        patch("layout_md_ocr.api.objects.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.objects.get_vlm_service", return_value=_FakeAsyncVLM(fail=True)),
    ):
        resp_vlm_fail = client.post(
            "/api/objects",
            files={"file": ("page.png", _png_bytes(), "image/png")},
        )
    assert resp_vlm_fail.status_code == 502
    assert "Traceback" not in resp_vlm_fail.text


def test_objects_parallel_vlm_concurrency_and_metadata() -> None:
    fake_dets = [
        {"type": "Title", "bbox": [10, 10, 190, 30], "confidence": 0.99},
        {"type": "Text", "bbox": [10, 35, 190, 60], "confidence": 0.95},
        {"type": "Table", "bbox": [10, 65, 190, 100], "confidence": 0.93},
        {"type": "Formula", "bbox": [10, 105, 190, 130], "confidence": 0.91},
        {"type": "List-item", "bbox": [10, 135, 190, 155], "confidence": 0.89},
    ]
    fake_vlm = _FakeAsyncVLM(delay_s=0.05)

    client = TestClient(app)
    with (
        patch("layout_md_ocr.api.objects.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.objects.get_vlm_service", return_value=fake_vlm),
    ):
        t0 = time.perf_counter()
        resp = client.post(
            "/api/objects",
            files={"file": ("doc.png", _png_bytes(), "image/png")},
            headers={"X-Request-ID": "req-parallel-001"},
        )
        elapsed = time.perf_counter() - t0

    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-parallel-001"
    body = resp.json()
    assert len(body["objects"]) == 5
    # 5 blocks * 50ms sequentially would be >= 250ms; concurrent execution finishes much faster
    assert fake_vlm.max_active >= 2
    assert elapsed < 0.22
    meta = body["metadata"]
    assert meta["request_id"] == "req-parallel-001"
    assert meta["block_count"] == 5
    assert meta["ocr_block_count"] == 5
    assert meta["token_usage"]["total_tokens"] == 325
    assert meta["segmentation_ms"] >= 0.0
    assert meta["vlm_ms"] >= 0.0
    assert meta["total_ms"] >= meta["vlm_ms"]
    assert body["markdown"]


def test_five_concurrent_objects_requests_no_race_or_memory_growth() -> None:
    """Acceptance test: 5 simultaneous /api/objects requests with zero race conditions."""

    async def _run() -> None:
        fake_dets = [
            {"type": "Title", "bbox": [10, 10, 190, 40], "confidence": 0.97},
            {"type": "Text", "bbox": [10, 50, 190, 120], "confidence": 0.94},
        ]
        fake_vlm = _FakeAsyncVLM(delay_s=0.02)
        payloads = [_png_bytes(200, 160, (200 + i, 210, 220)) for i in range(5)]

        transport = httpx.ASGITransport(app=app)
        with (
            patch("layout_md_ocr.api.objects.run_segmentation", return_value=fake_dets),
            patch("layout_md_ocr.api.objects.get_vlm_service", return_value=fake_vlm),
        ):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                tracemalloc.start()
                baseline_cur, _ = tracemalloc.get_traced_memory()

                async def _send(idx: int):
                    return await client.post(
                        "/api/objects",
                        files={"file": (f"img_{idx}.png", payloads[idx], "image/png")},
                        headers={"X-Request-ID": f"concurrent-{idx}"},
                    )

                responses = await asyncio.gather(*(_send(i) for i in range(5)))
                after_cur, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

        for idx, resp in enumerate(responses):
            assert resp.status_code == 200
            data = resp.json()
            assert resp.headers["X-Request-ID"] == f"concurrent-{idx}"
            assert data["metadata"]["request_id"] == f"concurrent-{idx}"
            assert len(data["objects"]) == 2
            assert all(obj["text"] for obj in data["objects"])

        # Memory delta stays small (well under 15 MB for 5 concurrent requests)
        assert (after_cur - baseline_cur) < 15 * 1024 * 1024
        assert peak > 0

    asyncio.run(_run())


def test_structured_logging_does_not_leak_sensitive_headers(caplog) -> None:
    client = TestClient(app)
    formatter = JSONLogFormatter()
    with caplog.at_level(logging.INFO, logger="layout_md_ocr"):
        resp = client.get(
            "/health",
            headers={
                "Authorization": "Bearer super-secret-token-xyz",
                "Cookie": "session=secret-cookie",
                "X-Request-ID": "log-check-42",
            },
        )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "log-check-42"

    formatted_lines = [formatter.format(rec) for rec in caplog.records]
    assert formatted_lines
    for line in formatted_lines:
        parsed = json.loads(line)
        assert "timestamp" in parsed
        assert "super-secret-token-xyz" not in line
        assert "secret-cookie" not in line


def test_pdf_endpoint_multipage_and_limits() -> None:
    fake_dets = [
        {"type": "Title", "bbox": [10, 10, 180, 40], "confidence": 0.98},
        {"type": "Text", "bbox": [10, 50, 180, 120], "confidence": 0.92},
    ]
    fake_vlm = _FakeAsyncVLM(delay_s=0.01)
    pdf_data = _pdf_bytes(num_pages=3)

    client = TestClient(app)
    with (
        patch("layout_md_ocr.api.pdf.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.pdf.get_vlm_service", return_value=fake_vlm),
    ):
        resp = client.post(
            "/api/pdf",
            files={"file": ("report.pdf", pdf_data, "application/pdf")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["page_count"] == 3
    assert [p["page_number"] for p in body["pages"]] == [1, 2, 3]
    assert "<!-- Page 1 -->" in body["markdown"]
    assert "<!-- Page 3 -->" in body["markdown"]
    assert body["metadata"]["page_count"] == 3
    assert body["metadata"]["block_count"] == 6
    assert body["metadata"]["render_ms"] >= 0.0

    # Page selection query param
    with (
        patch("layout_md_ocr.api.pdf.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.pdf.get_vlm_service", return_value=fake_vlm),
    ):
        resp_slice = client.post(
            "/api/pdf?pages=2-3&bbox_only=true",
            files={"file": ("report.pdf", pdf_data, "application/pdf")},
        )
    assert resp_slice.status_code == 200
    assert [p["page_number"] for p in resp_slice.json()["pages"]] == [2, 3]

    # Exceeding max_pdf_pages -> 400
    with patch.object(settings, "max_pdf_pages", 2):
        resp_too_many = client.post(
            "/api/pdf",
            files={"file": ("report.pdf", pdf_data, "application/pdf")},
        )
    assert resp_too_many.status_code == 400
    assert "maximum page limit" in resp_too_many.json()["detail"]

    # Exceeding max_pdf_size_mb -> 413
    with patch.object(settings, "max_pdf_size_mb", 0):
        resp_too_big = client.post(
            "/api/pdf",
            files={"file": ("report.pdf", pdf_data, "application/pdf")},
        )
    assert resp_too_big.status_code == 413

    # Non-PDF -> 400
    resp_wrong_ext = client.post(
        "/api/pdf",
        files={"file": ("image.png", _png_bytes(), "image/png")},
    )
    assert resp_wrong_ext.status_code == 400


def test_extract_endpoint_preset_invoice_with_bbox_grounding() -> None:
    fake_dets = [
        {"type": "Title", "bbox": [40, 20, 460, 60], "confidence": 0.99},
        {"type": "Text", "bbox": [40, 70, 300, 100], "confidence": 0.96},
        {"type": "Text", "bbox": [40, 110, 420, 140], "confidence": 0.95},
        {"type": "Text", "bbox": [40, 200, 460, 240], "confidence": 0.94},
    ]
    ocr_texts = [
        "HÓA ĐƠN GIÁ TRỊ GIA TĂNG",
        "Số hóa đơn: INV-2026-0088",
        "Đơn vị bán hàng: Công ty TNHH MoMo AI - MST: 0312345678",
        "Tổng cộng tiền thanh toán: 1.650.000 VND",
    ]

    class _InvoiceVLM:
        def __init__(self) -> None:
            self._idx = 0

        async def extract_markdown_with_usage(self, image_bytes: bytes, block_type: str | None = None):
            txt = ocr_texts[self._idx]
            self._idx += 1
            return VLMResult(
                text=txt,
                usage=TokenUsage(prompt_tokens=40, completion_tokens=10, total_tokens=50),
            )

        async def extract_structured_json(self, prompt: str, json_schema: dict, **kwargs):
            # Return invoice_number with explicit block_id ref, omit total_amount ref to test text_grounding fallback
            return StructuredVLMResult(
                data={
                    "data": {
                        "invoice_number": "INV-2026-0088",
                        "seller_name": "Công ty TNHH MoMo AI",
                        "seller_tax_id": "0312345678",
                        "currency": "VND",
                        "total_amount": 1650000.0,
                        "line_items": [],
                    },
                    "field_sources": {
                        "invoice_number": ["B1"],
                        "seller_name": ["B2"],
                    },
                },
                raw_text="{}",
                usage=TokenUsage(prompt_tokens=150, completion_tokens=80, total_tokens=230),
            )

    client = TestClient(app)
    with (
        patch("layout_md_ocr.api.extract.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.extract.get_vlm_service", return_value=_InvoiceVLM()),
    ):
        resp = client.post(
            "/api/extract",
            files={"file": ("invoice.png", _png_bytes(500, 300), "image/png")},
            data={"preset": "invoice"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["preset"] == "invoice"
    assert body["validation_status"] == "valid"
    assert body["data"]["invoice_number"] == "INV-2026-0088"
    assert body["data"]["total_amount"] == 1650000.0

    fields_by_path = {f["field_path"]: f for f in body["fields"]}
    # Grounded via VLM block_id reference
    assert fields_by_path["invoice_number"]["bbox"] == [40, 70, 300, 100]
    assert fields_by_path["invoice_number"]["match_method"] == "vlm_block_ref"
    # Grounded automatically via deterministic text/digit matching fallback
    assert fields_by_path["total_amount"]["bbox"] == [40, 200, 460, 240]
    assert fields_by_path["total_amount"]["match_method"] == "text_grounding"
    assert body["metadata"]["token_usage"]["total_tokens"] == 430


def test_extract_endpoint_custom_json_schema_and_validation_errors() -> None:
    fake_dets = [{"type": "Text", "bbox": [10, 10, 190, 60], "confidence": 0.95}]
    custom_schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "contract_id": {"type": "string"},
                "signed_year": {"type": "integer"},
            },
            "required": ["contract_id", "signed_year"],
        }
    )

    class _CustomVLM:
        async def extract_markdown_with_usage(self, image_bytes: bytes, block_type: str | None = None):
            return VLMResult(text="Contract HD-99 signed in 2026")

        async def extract_structured_json(self, prompt: str, json_schema: dict, **kwargs):
            return StructuredVLMResult(
                data={
                    "data": {"contract_id": "HD-99", "signed_year": 2026},
                    "field_sources": {"contract_id": ["B0"], "signed_year": ["B0"]},
                },
                raw_text="{}",
            )

    client = TestClient(app)
    with (
        patch("layout_md_ocr.api.extract.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.extract.get_vlm_service", return_value=_CustomVLM()),
    ):
        resp = client.post(
            "/api/extract",
            files={"file": ("contract.pdf", _pdf_bytes(1), "application/pdf")},
            data={"schema_json": custom_schema},
        )
    assert resp.status_code == 200
    assert resp.json()["data"] == {"contract_id": "HD-99", "signed_year": 2026}
    assert resp.json()["fields"][0]["bbox"] == [10, 10, 190, 60]

    # Missing both preset and schema_json -> 400
    resp_missing = client.post(
        "/api/extract",
        files={"file": ("doc.png", _png_bytes(), "image/png")},
    )
    assert resp_missing.status_code == 400

    # Invalid JSON in schema_json -> 400
    resp_bad_json = client.post(
        "/api/extract",
        files={"file": ("doc.png", _png_bytes(), "image/png")},
        data={"schema_json": "{not valid json"},
    )
    assert resp_bad_json.status_code == 400
