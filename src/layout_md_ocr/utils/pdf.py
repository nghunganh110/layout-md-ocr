"""PDF validation, page-range parsing, and multi-backend rendering utilities."""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import HTTPException
from PIL import Image

from layout_md_ocr.settings import settings

logger = logging.getLogger("layout_md_ocr.pdf")


def parse_page_selection(pages_spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page selection like '1-3,5' into sorted unique page numbers."""
    if not pages_spec or not pages_spec.strip():
        return list(range(1, total_pages + 1))

    selected: set[int] = set()
    for part in pages_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            try:
                start = int(bounds[0].strip()) if bounds[0].strip() else 1
                end = int(bounds[1].strip()) if bounds[1].strip() else total_pages
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid page range syntax: '{token}'"
                ) from exc
            if start < 1 or end < start:
                raise HTTPException(
                    status_code=400, detail=f"Invalid page range bounds: '{token}'"
                )
            for p in range(start, min(end, total_pages) + 1):
                selected.add(p)
        else:
            try:
                page_num = int(token)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid page number: '{token}'"
                ) from exc
            if page_num < 1 or page_num > total_pages:
                raise HTTPException(
                    status_code=400,
                    detail=f"Requested page {page_num} is out of bounds (1..{total_pages}).",
                )
            selected.add(page_num)

    if not selected:
        raise HTTPException(status_code=400, detail="No valid pages selected.")
    return sorted(selected)


def validate_pdf_bytes(filename: str, payload: bytes) -> None:
    """Validate PDF filename, size limit, and PDF header."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext != "pdf":
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    max_bytes = settings.max_pdf_size_mb * 1024 * 1024
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"PDF too large. Maximum allowed size is {settings.max_pdf_size_mb} MB.",
        )

    if not payload.lstrip()[:5].startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file header.")


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Determine the number of pages in a PDF without rendering every page."""
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            return len(doc)
        finally:
            doc.close()
    except ImportError:
        pass
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted PDF file.") from exc

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        return len(reader.pages)
    except ImportError:
        pass
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted PDF file.") from exc

    try:
        from pdf2image import pdfinfo_from_bytes

        info = pdfinfo_from_bytes(pdf_bytes)
        return int(info["Pages"])
    except ImportError as exc:
        raise HTTPException(
            status_code=502,
            detail="No PDF inspection backend available (install pdf2image or pypdfium2).",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted PDF file.") from exc


def render_pdf_pages(
    pdf_bytes: bytes,
    page_numbers: list[int],
    dpi: int | None = None,
) -> list[tuple[int, Image.Image]]:
    """Render selected 1-based PDF pages to RGB PIL Images.

    Tries `pdf2image` (poppler) first, then `pypdfium2`, then `pdftoppm` CLI.
    """
    render_dpi = dpi or settings.pdf_dpi
    if not page_numbers:
        return []

    # Backend 1: pdf2image (poppler-utils)
    try:
        from pdf2image import convert_from_bytes

        rendered: list[tuple[int, Image.Image]] = []
        for page_num in page_numbers:
            imgs = convert_from_bytes(
                pdf_bytes,
                dpi=render_dpi,
                first_page=page_num,
                last_page=page_num,
                fmt="png",
            )
            if imgs:
                rendered.append((page_num, imgs[0].convert("RGB")))
        return rendered
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "pdf2image rendering failed; trying fallback backend",
            extra={"error_type": type(exc).__name__},
        )

    # Backend 2: pypdfium2 (fast native PDFium renderer)
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(pdf_bytes)
        scale = render_dpi / 72.0
        rendered_pdfium: list[tuple[int, Image.Image]] = []
        try:
            for page_num in page_numbers:
                page = doc[page_num - 1]
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil().convert("RGB")
                rendered_pdfium.append((page_num, pil_img))
        finally:
            doc.close()
        return rendered_pdfium
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "pypdfium2 rendering failed; trying pdftoppm fallback",
            extra={"error_type": type(exc).__name__},
        )

    # Backend 3: pdftoppm CLI
    pdftoppm_bin = shutil.which("pdftoppm")
    if pdftoppm_bin:
        rendered_cli: list[tuple[int, Image.Image]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_file = tmp / "input.pdf"
            pdf_file.write_bytes(pdf_bytes)
            for page_num in page_numbers:
                prefix = tmp / f"page_{page_num}"
                proc = subprocess.run(
                    [
                        pdftoppm_bin,
                        "-png",
                        "-r",
                        str(render_dpi),
                        "-f",
                        str(page_num),
                        "-l",
                        str(page_num),
                        str(pdf_file),
                        str(prefix),
                    ],
                    check=False,
                    capture_output=True,
                )
                if proc.returncode != 0:
                    raise HTTPException(status_code=400, detail="Failed to render PDF page.")
                matches = sorted(tmp.glob(f"page_{page_num}-*.png"))
                if not matches:
                    raise HTTPException(status_code=400, detail="PDF rendering produced no output.")
                with Image.open(matches[0]) as opened:
                    rendered_cli.append((page_num, opened.convert("RGB")))
        return rendered_cli

    raise HTTPException(
        status_code=502,
        detail="No PDF rendering backend available. Install poppler-utils/pdf2image or pypdfium2.",
    )
