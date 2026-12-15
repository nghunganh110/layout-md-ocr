"""Generate a reproducible multilingual (Vietnamese + English) document benchmark dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

FONT_REGULAR_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REGULAR_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_block(
    draw: ImageDraw.ImageDraw,
    bbox: list[int],
    lines: list[str],
    *,
    font_size: int = 20,
    bold: bool = False,
    border: bool = False,
    fill_bg: tuple[int, int, int] | None = None,
) -> None:
    x1, y1, x2, y2 = bbox
    if fill_bg:
        draw.rectangle([x1, y1, x2, y2], fill=fill_bg)
    if border:
        draw.rectangle([x1, y1, x2, y2], outline=(160, 160, 160), width=1)
    font = _load_font(font_size, bold=bold)
    cursor_y = y1 + 8
    line_step = int(font_size * 1.35)
    for line in lines:
        draw.text((x1 + 10, cursor_y), line, fill=(20, 20, 20), font=font)
        cursor_y += line_step


def _create_two_column_doc(out_dir: Path) -> tuple[Image.Image, dict[str, Any]]:
    width, height = 1000, 1280
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    blocks = [
        {
            "type": "Title",
            "bbox": [40, 30, 960, 110],
            "text": "# Kiến trúc OCR Đa Phương Thức Cho Tài Liệu Tiếng Việt",
            "render_lines": ["Kiến trúc OCR Đa Phương Thức Cho Tài Liệu Tiếng Việt"],
            "font_size": 28,
            "bold": True,
        },
        {
            "type": "Section-header",
            "bbox": [40, 140, 470, 190],
            "text": "## 1. Tổng quan hệ thống",
            "render_lines": ["1. Tổng quan hệ thống"],
            "font_size": 22,
            "bold": True,
        },
        {
            "type": "Text",
            "bbox": [40, 205, 470, 520],
            "text": (
                "Hệ thống kết hợp YOLOv8 DocLayNet để phân vùng bố cục "
                "và mô hình VLM tương thích OpenAI để trích xuất Markdown chính xác."
            ),
            "render_lines": [
                "Hệ thống kết hợp YOLOv8 DocLayNet",
                "để phân vùng bố cục và mô hình VLM",
                "tương thích OpenAI để trích xuất",
                "Markdown chính xác theo thứ tự đọc.",
            ],
            "font_size": 19,
        },
        {
            "type": "Text",
            "bbox": [40, 550, 470, 820],
            "text": (
                "Thuật toán sắp xếp thứ tự đọc tách các khối toàn trang "
                "và phân cụm cột trái sang phải để không trộn nội dung."
            ),
            "render_lines": [
                "Thuật toán sắp xếp thứ tự đọc tách",
                "các khối toàn trang và phân cụm cột",
                "trái sang phải để không trộn nội dung.",
            ],
            "font_size": 19,
        },
        {
            "type": "Section-header",
            "bbox": [530, 140, 960, 190],
            "text": "## 2. Công thức đánh giá",
            "render_lines": ["2. Công thức đánh giá"],
            "font_size": 22,
            "bold": True,
        },
        {
            "type": "Formula",
            "bbox": [530, 210, 960, 320],
            "text": "$$F_1 = \\frac{2 \\cdot P \\cdot R}{P + R}$$",
            "render_lines": ["F1 = (2 * P * R) / (P + R)"],
            "font_size": 22,
            "border": True,
            "fill_bg": (248, 250, 252),
        },
        {
            "type": "Text",
            "bbox": [530, 350, 960, 620],
            "text": (
                "Xử lý bất đồng bộ bằng asyncio.gather và Semaphore giúp giảm "
                "độ trễ p95 đáng kể khi trang có nhiều khối nội dung."
            ),
            "render_lines": [
                "Xử lý bất đồng bộ bằng asyncio.gather",
                "và Semaphore giúp giảm độ trễ p95",
                "đáng kể khi trang có nhiều khối.",
            ],
            "font_size": 19,
        },
        {
            "type": "Page-footer",
            "bbox": [40, 1180, 960, 1240],
            "text": "Trang 1 - Báo cáo kỹ thuật MoMo AI Layout OCR 2026",
            "render_lines": ["Trang 1 - Báo cáo kỹ thuật MoMo AI Layout OCR 2026"],
            "font_size": 16,
        },
    ]

    for blk in blocks:
        _draw_block(
            draw,
            blk["bbox"],
            blk["render_lines"],
            font_size=blk.get("font_size", 19),
            bold=blk.get("bold", False),
            border=blk.get("border", False),
            fill_bg=blk.get("fill_bg"),
        )

    out_path = out_dir / "doc_01_two_column.png"
    img.save(out_path, "PNG")
    gt_blocks = [
        {"type": b["type"], "bbox": b["bbox"], "text": b["text"], "confidence": 0.96}
        for b in blocks
    ]
    return img, {
        "id": "doc_01_two_column",
        "category": "two_column_vietnamese_formula",
        "file": out_path.name,
        "width": width,
        "height": height,
        "blocks": gt_blocks,
        "reference_markdown": "\n\n".join(b["text"] for b in blocks),
    }


def _create_table_report_doc(out_dir: Path) -> tuple[Image.Image, dict[str, Any]]:
    width, height = 1000, 1180
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    table_md = (
        "| Quý | Doanh thu (tỷ VND) | Chi phí (tỷ VND) | Tăng trưởng |\n"
        "| --- | --- | --- | --- |\n"
        "| Q1/2026 | 120.5 | 84.2 | +14.2% |\n"
        "| Q2/2026 | 138.0 | 91.0 | +18.5% |\n"
        "| Q3/2026 | 152.4 | 96.8 | +21.1% |\n"
        "| Q4/2026 | 175.0 | 105.5 | +24.8% |"
    )

    blocks = [
        {
            "type": "Title",
            "bbox": [40, 30, 960, 100],
            "text": "# Báo Cáo Kết Quả Kinh Doanh Năm 2026",
            "render_lines": ["Báo Cáo Kết Quả Kinh Doanh Năm 2026"],
            "font_size": 28,
            "bold": True,
        },
        {
            "type": "Text",
            "bbox": [40, 120, 960, 210],
            "text": "Bảng dưới đây tổng hợp doanh thu, chi phí vận hành và tốc độ tăng trưởng theo từng quý.",
            "render_lines": [
                "Bảng dưới đây tổng hợp doanh thu, chi phí vận hành và",
                "tốc độ tăng trưởng theo từng quý trong năm tài chính 2026.",
            ],
            "font_size": 19,
        },
        {
            "type": "Table",
            "bbox": [40, 240, 960, 620],
            "text": table_md,
            "render_lines": [
                "Quý       | Doanh thu (tỷ VND) | Chi phí (tỷ VND) | Tăng trưởng",
                "---------------------------------------------------------------",
                "Q1/2026   | 120.5              | 84.2             | +14.2%",
                "Q2/2026   | 138.0              | 91.0             | +18.5%",
                "Q3/2026   | 152.4              | 96.8             | +21.1%",
                "Q4/2026   | 175.0              | 105.5            | +24.8%",
            ],
            "font_size": 20,
            "border": True,
            "fill_bg": (250, 250, 250),
        },
        {
            "type": "Section-header",
            "bbox": [40, 660, 960, 710],
            "text": "## Nhận xét chính",
            "render_lines": ["Nhận xét chính"],
            "font_size": 22,
            "bold": True,
        },
        {
            "type": "List-item",
            "bbox": [40, 725, 960, 785],
            "text": "- Biên lợi nhuận gộp cải thiện liên tục qua 4 quý.",
            "render_lines": ["- Biên lợi nhuận gộp cải thiện liên tục qua 4 quý."],
            "font_size": 19,
        },
        {
            "type": "List-item",
            "bbox": [40, 800, 960, 860],
            "text": "- Doanh thu Q4 đạt mức cao nhất 175.0 tỷ VND.",
            "render_lines": ["- Doanh thu Q4 đạt mức cao nhất 175.0 tỷ VND."],
            "font_size": 19,
        },
    ]

    for blk in blocks:
        _draw_block(
            draw,
            blk["bbox"],
            blk["render_lines"],
            font_size=blk.get("font_size", 19),
            bold=blk.get("bold", False),
            border=blk.get("border", False),
            fill_bg=blk.get("fill_bg"),
        )

    out_path = out_dir / "doc_02_table_report.png"
    img.save(out_path, "PNG")
    gt_blocks = [
        {"type": b["type"], "bbox": b["bbox"], "text": b["text"], "confidence": 0.95}
        for b in blocks
    ]
    return img, {
        "id": "doc_02_table_report",
        "category": "table_financial_vietnamese",
        "file": out_path.name,
        "width": width,
        "height": height,
        "blocks": gt_blocks,
        "reference_markdown": "\n\n".join(b["text"] for b in blocks),
    }


def _create_vietnamese_invoice_doc(out_dir: Path) -> tuple[Image.Image, dict[str, Any]]:
    width, height = 1000, 1280
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    items_table_md = (
        "| STT | Tên hàng hóa, dịch vụ | Số lượng | Đơn giá | Thành tiền |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | Gói API OCR Production | 2 | 5000000 | 10000000 |\n"
        "| 2 | Dịch vụ triển khai vLLM | 1 | 5000000 | 5000000 |"
    )

    blocks = [
        {
            "type": "Title",
            "bbox": [40, 30, 960, 100],
            "text": "# HÓA ĐƠN GIÁ TRỊ GIA TĂNG",
            "render_lines": ["HÓA ĐƠN GIÁ TRỊ GIA TĂNG (VAT INVOICE)"],
            "font_size": 28,
            "bold": True,
        },
        {
            "type": "Text",
            "bbox": [40, 120, 480, 175],
            "text": "Số hóa đơn: HD-2026-0148",
            "render_lines": ["Số hóa đơn: HD-2026-0148"],
            "font_size": 20,
        },
        {
            "type": "Text",
            "bbox": [520, 120, 960, 175],
            "text": "Ngày hóa đơn: 2026-12-14",
            "render_lines": ["Ngày hóa đơn: 2026-12-14"],
            "font_size": 20,
        },
        {
            "type": "Text",
            "bbox": [40, 200, 960, 290],
            "text": "Đơn vị bán hàng: Công ty Cổ phần Công nghệ MoMo AI\nMã số thuế: 0314159265",
            "render_lines": [
                "Đơn vị bán hàng: Công ty Cổ phần Công nghệ MoMo AI",
                "Mã số thuế: 0314159265",
            ],
            "font_size": 19,
            "border": True,
        },
        {
            "type": "Text",
            "bbox": [40, 310, 960, 400],
            "text": "Đơn vị mua hàng: Công ty TNHH Thương mại Minh Phát\nMã số thuế: 0109876543",
            "render_lines": [
                "Đơn vị mua hàng: Công ty TNHH Thương mại Minh Phát",
                "Mã số thuế: 0109876543",
            ],
            "font_size": 19,
            "border": True,
        },
        {
            "type": "Table",
            "bbox": [40, 430, 960, 740],
            "text": items_table_md,
            "render_lines": [
                "STT | Tên hàng hóa, dịch vụ      | SL | Đơn giá   | Thành tiền",
                "---------------------------------------------------------------",
                "1   | Gói API OCR Production     | 2  | 5.000.000 | 10.000.000",
                "2   | Dịch vụ triển khai vLLM    | 1  | 5.000.000 | 5.000.000",
            ],
            "font_size": 19,
            "border": True,
            "fill_bg": (250, 250, 250),
        },
        {
            "type": "Text",
            "bbox": [460, 770, 960, 880],
            "text": "Cộng tiền hàng: 15.000.000 VND\nTiền thuế GTGT (10%): 1.500.000 VND",
            "render_lines": [
                "Cộng tiền hàng: 15.000.000 VND",
                "Tiền thuế GTGT (10%): 1.500.000 VND",
            ],
            "font_size": 20,
        },
        {
            "type": "Text",
            "bbox": [460, 900, 960, 975],
            "text": "Tổng cộng tiền thanh toán: 16.500.000 VND",
            "render_lines": ["Tổng cộng tiền thanh toán: 16.500.000 VND"],
            "font_size": 22,
            "bold": True,
            "border": True,
            "fill_bg": (245, 248, 255),
        },
    ]

    for blk in blocks:
        _draw_block(
            draw,
            blk["bbox"],
            blk["render_lines"],
            font_size=blk.get("font_size", 19),
            bold=blk.get("bold", False),
            border=blk.get("border", False),
            fill_bg=blk.get("fill_bg"),
        )

    out_path = out_dir / "doc_03_vn_invoice.png"
    img.save(out_path, "PNG")
    gt_blocks = [
        {"type": b["type"], "bbox": b["bbox"], "text": b["text"], "confidence": 0.97}
        for b in blocks
    ]
    gt_extract = {
        "preset": "invoice",
        "data": {
            "invoice_number": "HD-2026-0148",
            "invoice_date": "2026-12-14",
            "seller_name": "Công ty Cổ phần Công nghệ MoMo AI",
            "seller_tax_id": "0314159265",
            "buyer_name": "Công ty TNHH Thương mại Minh Phát",
            "buyer_tax_id": "0109876543",
            "currency": "VND",
            "subtotal": 15000000.0,
            "tax_amount": 1500000.0,
            "total_amount": 16500000.0,
            "line_items": [
                {
                    "description": "Gói API OCR Production",
                    "quantity": 2.0,
                    "unit_price": 5000000.0,
                    "amount": 10000000.0,
                },
                {
                    "description": "Dịch vụ triển khai vLLM",
                    "quantity": 1.0,
                    "unit_price": 5000000.0,
                    "amount": 5000000.0,
                },
            ],
        },
        "field_sources": {
            "invoice_number": ["B1"],
            "invoice_date": ["B2"],
            "seller_name": ["B3"],
            "seller_tax_id": ["B3"],
            "buyer_name": ["B4"],
            "buyer_tax_id": ["B4"],
            "currency": ["B7"],
            "subtotal": ["B6"],
            "tax_amount": ["B6"],
            "total_amount": ["B7"],
            "line_items[0].description": ["B5"],
            "line_items[0].quantity": ["B5"],
            "line_items[0].unit_price": ["B5"],
            "line_items[0].amount": ["B5"],
            "line_items[1].description": ["B5"],
            "line_items[1].quantity": ["B5"],
            "line_items[1].unit_price": ["B5"],
            "line_items[1].amount": ["B5"],
        },
        "expected_bboxes": {
            "invoice_number": [40, 120, 480, 175],
            "invoice_date": [520, 120, 960, 175],
            "seller_name": [40, 200, 960, 290],
            "seller_tax_id": [40, 200, 960, 290],
            "buyer_name": [40, 310, 960, 400],
            "buyer_tax_id": [40, 310, 960, 400],
            "subtotal": [460, 770, 960, 880],
            "tax_amount": [460, 770, 960, 880],
            "total_amount": [460, 900, 960, 975],
        },
    }
    return img, {
        "id": "doc_03_vn_invoice",
        "category": "vietnamese_vat_invoice",
        "file": out_path.name,
        "width": width,
        "height": height,
        "blocks": gt_blocks,
        "reference_markdown": "\n\n".join(b["text"] for b in blocks),
        "extraction": gt_extract,
    }


def _create_vietnamese_form_doc(out_dir: Path) -> tuple[Image.Image, dict[str, Any]]:
    width, height = 1000, 1100
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    blocks = [
        {
            "type": "Title",
            "bbox": [40, 30, 960, 100],
            "text": "# ĐƠN ĐĂNG KÝ TÀI KHOẢN DOANH NGHIỆP",
            "render_lines": ["ĐƠN ĐĂNG KÝ TÀI KHOẢN DOANH NGHIỆP"],
            "font_size": 26,
            "bold": True,
        },
        {
            "type": "Text",
            "bbox": [40, 125, 460, 175],
            "text": "Mẫu số: MS-01/DKDN",
            "render_lines": ["Mẫu số: MS-01/DKDN"],
            "font_size": 20,
        },
        {
            "type": "Text",
            "bbox": [520, 125, 960, 175],
            "text": "Mã hồ sơ: HS-2026-8821",
            "render_lines": ["Mã hồ sơ: HS-2026-8821"],
            "font_size": 20,
        },
        {
            "type": "Text",
            "bbox": [40, 210, 960, 270],
            "text": "Họ và tên người đại diện: Nguyễn Minh Anh",
            "render_lines": ["Họ và tên người đại diện: Nguyễn Minh Anh"],
            "font_size": 20,
            "border": True,
        },
        {
            "type": "Text",
            "bbox": [40, 295, 960, 355],
            "text": "Ngày nộp hồ sơ: 2026-12-14",
            "render_lines": ["Ngày nộp hồ sơ: 2026-12-14"],
            "font_size": 20,
            "border": True,
        },
        {
            "type": "Text",
            "bbox": [40, 380, 960, 480],
            "text": "Email liên hệ: minhanh@momoai.vn\nSố điện thoại: 0909123456",
            "render_lines": [
                "Email liên hệ: minhanh@momoai.vn",
                "Số điện thoại: 0909123456",
            ],
            "font_size": 20,
            "border": True,
        },
    ]

    for blk in blocks:
        _draw_block(
            draw,
            blk["bbox"],
            blk["render_lines"],
            font_size=blk.get("font_size", 20),
            bold=blk.get("bold", False),
            border=blk.get("border", False),
        )

    out_path = out_dir / "doc_04_vn_form.png"
    img.save(out_path, "PNG")
    gt_blocks = [
        {"type": b["type"], "bbox": b["bbox"], "text": b["text"], "confidence": 0.96}
        for b in blocks
    ]
    gt_extract = {
        "preset": "form",
        "data": {
            "form_title": "ĐƠN ĐĂNG KÝ TÀI KHOẢN DOANH NGHIỆP",
            "form_code": "MS-01/DKDN",
            "applicant_name": "Nguyễn Minh Anh",
            "date": "2026-12-14",
            "reference_number": "HS-2026-8821",
            "fields": {
                "email": "minhanh@momoai.vn",
                "phone": "0909123456",
            },
        },
        "field_sources": {
            "form_title": ["B0"],
            "form_code": ["B1"],
            "reference_number": ["B2"],
            "applicant_name": ["B3"],
            "date": ["B4"],
            "fields.email": ["B5"],
            "fields.phone": ["B5"],
        },
        "expected_bboxes": {
            "form_title": [40, 30, 960, 100],
            "form_code": [40, 125, 460, 175],
            "reference_number": [520, 125, 960, 175],
            "applicant_name": [40, 210, 960, 270],
            "date": [40, 295, 960, 355],
            "fields.email": [40, 380, 960, 480],
            "fields.phone": [40, 380, 960, 480],
        },
    }
    return img, {
        "id": "doc_04_vn_form",
        "category": "vietnamese_admin_form",
        "file": out_path.name,
        "width": width,
        "height": height,
        "blocks": gt_blocks,
        "reference_markdown": "\n\n".join(b["text"] for b in blocks),
        "extraction": gt_extract,
    }


def generate_dataset(out_dir: Path | None = None) -> Path:
    """Create all benchmark images, multi-page PDF, and ground_truth.json."""
    target_dir = out_dir or (Path(__file__).resolve().parent / "dataset")
    target_dir.mkdir(parents=True, exist_ok=True)

    img1, meta1 = _create_two_column_doc(target_dir)
    img2, meta2 = _create_table_report_doc(target_dir)
    img3, meta3 = _create_vietnamese_invoice_doc(target_dir)
    _, meta4 = _create_vietnamese_form_doc(target_dir)

    pdf_path = target_dir / "doc_05_multipage.pdf"
    img1.save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=[img2, img3])

    manifest = {
        "dataset_version": "1.0.0",
        "documents": [meta1, meta2, meta3, meta4],
        "multipage_pdf": {
            "id": "doc_05_multipage",
            "file": pdf_path.name,
            "page_doc_ids": [meta1["id"], meta2["id"], meta3["id"]],
        },
    }

    gt_path = target_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return gt_path


if __name__ == "__main__":
    path = generate_dataset()
    print(f"Generated benchmark dataset at: {path}")
