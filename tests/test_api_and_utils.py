"""Unit and FastAPI endpoint tests for layout-md-ocr."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from layout_md_ocr import Settings, __version__, pad_to_multiple_of_28
from layout_md_ocr.main import app
from layout_md_ocr.services.vlm import _strip_code_fence


def _png_bytes(width: int = 100, height: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


def test_pad_to_multiple_of_28() -> None:
    small = Image.new("RGB", (10, 15), (0, 0, 0))
    padded = pad_to_multiple_of_28(small)
    assert padded.size == (28, 28)

    exact = Image.new("RGB", (56, 84), (0, 0, 0))
    assert pad_to_multiple_of_28(exact) is exact

    odd = Image.new("RGB", (30, 57), (0, 0, 0))
    assert pad_to_multiple_of_28(odd).size == (56, 84)


def test_settings_defaults_without_api_key() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.port == 8000
    assert cfg.openai_api_key == ""


def test_strip_code_fence() -> None:
    assert _strip_code_fence("```markdown\n# Title\nBody\n```") == "# Title\nBody"
    assert _strip_code_fence("Plain text") == "Plain text"


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": __version__}


def test_rejects_unsupported_extension_with_400() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/objects",
        files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert resp.status_code == 400
    assert "File type not allowed" in resp.json()["detail"]


def test_bbox_only_skips_vlm_and_clamps_coordinates() -> None:
    fake_dets = [
        {"type": "Text", "bbox": [-5.0, 10.0, 150.0, 70.0], "confidence": 0.95},
        {"type": "Picture", "bbox": [10.0, 10.0, 50.0, 50.0], "confidence": 0.88},
    ]
    client = TestClient(app)
    with (
        patch("layout_md_ocr.api.objects.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.objects.get_vlm_service") as mock_vlm_getter,
    ):
        resp = client.post(
            "/api/objects?bbox_only=true",
            files={"file": ("page.png", _png_bytes(100, 80), "image/png")},
        )
    assert resp.status_code == 200
    mock_vlm_getter.assert_not_called()
    objs = resp.json()["objects"]
    assert len(objs) == 2
    assert objs[0]["bbox"] == [0, 10, 100, 70]
    assert objs[0]["text"] is None


def test_full_pipeline_calls_vlm_only_on_text_blocks() -> None:
    fake_dets = [
        {"type": "Title", "bbox": [10.0, 10.0, 90.0, 30.0], "confidence": 0.99},
        {"type": "Picture", "bbox": [10.0, 35.0, 90.0, 75.0], "confidence": 0.91},
    ]
    fake_vlm = MagicMock()
    fake_vlm.extract_markdown.return_value = "# Document Title"

    client = TestClient(app)
    with (
        patch("layout_md_ocr.api.objects.run_segmentation", return_value=fake_dets),
        patch("layout_md_ocr.api.objects.get_vlm_service", return_value=fake_vlm),
    ):
        resp = client.post(
            "/api/objects",
            files={"file": ("page.png", _png_bytes(100, 80), "image/png")},
        )
    assert resp.status_code == 200
    objs = resp.json()["objects"]
    assert objs[0]["text"] == "# Document Title"
    assert objs[1]["text"] is None
    assert fake_vlm.extract_markdown.call_count == 1
