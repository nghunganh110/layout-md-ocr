"""Unit tests for scripts/merge_markdown.py."""

from __future__ import annotations

from pathlib import Path

from merge_markdown import extract_page_number, find_markdown_files, merge_markdown_files


def test_extract_page_number_variants() -> None:
    assert extract_page_number("doc_page_12.md") == 12
    assert extract_page_number("page3.md") == 3
    assert extract_page_number("intro.md") is None


def test_merge_markdown_orders_pages_and_rewrites_images(tmp_path: Path) -> None:
    src_dir = tmp_path / "pages"
    src_dir.mkdir()
    (src_dir / "fig1.png").write_bytes(b"fake-png-1")
    (src_dir / "doc_page_2.md").write_text("Page 2 content", encoding="utf-8")
    (src_dir / "doc_page_1.md").write_text("Page 1 ![chart](fig1.png)", encoding="utf-8")

    found = find_markdown_files(str(src_dir))
    assert [Path(p).name for p in found] == ["doc_page_1.md", "doc_page_2.md"]

    out_md = tmp_path / "merged.md"
    media_dir = tmp_path / "media"
    merge_markdown_files([str(src_dir)], str(out_md), str(media_dir))

    merged = out_md.read_text(encoding="utf-8")
    assert merged.index("Page 1") < merged.index("Page 2")
    assert "![chart](media/fig1.png)" in merged
    assert (media_dir / "fig1.png").read_bytes() == b"fake-png-1"
